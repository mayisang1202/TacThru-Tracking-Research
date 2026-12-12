"""Serve a local, resumable browser interface for sampled tracking review."""

import argparse
import copy
import json
import secrets
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml

from utils.sensor_io import FramePreprocessor, SensorConfig
from utils.sensor_review import ReviewSession


class ReviewImages:
    def __init__(self, session):
        self.session = session
        config = copy.deepcopy(session.metadata['config'])
        config['tracking']['reference_path'] = str(session.recording / 'reference.npz')
        if config['camera']['undistort']:
            config['intrinsics_path'] = str(session.recording / 'intrinsics.yaml')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            self.preprocess = FramePreprocessor(SensorConfig(path))
        if self.preprocess.geometry != session.metadata['geometry']:
            raise ValueError('预处理几何与记录不符')
        self.reference = np.load(session.recording / 'reference_px.npy', allow_pickle=False).tolist()

    def png(self, index=None):
        if index is None:
            path = self.session.recording / 'reference.png'
            if not path.exists():
                raise ValueError('本段记录没有参考预览，无法提供参考图')
            # save_reference stores the processed, numbered reference preview.
            return path.read_bytes()
        if not 0 <= index < len(self.session.frames):
            raise ValueError('帧号超出范围')
        path = self.session.recording / self.session.frames[index]['raw_file']
        frame = self.preprocess(cv2.imread(str(path)))
        ok, png = cv2.imencode('.png', frame)
        if not ok:
            raise OSError('无法生成显示图像')
        return png.tobytes()


def handler_for(session, images, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, data, content_type='application/json; charset=utf-8'):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def route(self):
            url = urlsplit(self.path)
            prefix = '/' + token + '/'
            if not url.path.startswith(prefix):
                raise ValueError('请使用终端打印的完整核对网址')
            return url.path[len(prefix):], parse_qs(url.query)

        def do_GET(self):
            try:
                route, query = self.route()
                if route == '':
                    self.reply(200, (Path(__file__).resolve().parents[1] / 'utils/review_ui.html').read_bytes(), 'text/html; charset=utf-8')
                elif route == 'state':
                    self.reply(200, {'state': session.state, 'markers': session.n, 'frames': session.frames,
                                     'tracks': session.tracks, 'reference': images.reference,
                                     'has_reference_image': (session.recording / 'reference.png').exists(),
                                     'report': session.report(), 'output': str(session.output)})
                elif route == 'image':
                    index = int(query['index'][0]) if 'index' in query else None
                    self.reply(200, images.png(index), 'image/png')
                elif route == 'report':
                    self.reply(200, (session.output / 'report.txt').read_bytes(), 'text/plain; charset=utf-8')
                else:
                    self.reply(404, {'error': '未知请求'})
            except (OSError, ValueError, KeyError, cv2.error) as error:
                self.reply(400, {'error': str(error)})

        def do_POST(self):
            try:
                route, _ = self.route()
                if route not in ('label', 'center'):
                    raise ValueError('未知请求')
                origin = self.headers.get('Origin')
                if origin and origin != f"http://{self.headers.get('Host')}":
                    raise ValueError('不接受其他网页的写入请求')
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 2048:
                    raise ValueError('请求大小不正确')
                body = json.loads(self.rfile.read(length))
                if type(body.get('frame')) is not int or type(body.get('marker')) is not int:
                    raise ValueError('帧和点编号必须为整数')
                if route == 'label':
                    if body.get('label') is not None and not isinstance(body['label'], str):
                        raise ValueError('标签必须是字符串')
                    session.annotate(body['frame'], body['marker'], body.get('label'))
                else:
                    session.annotate_center(body['frame'], body['marker'], body['center'])
                self.reply(200, {'labels': session.state['labels'], 'centers': session.state['centers'],
                                 'report': session.report()})
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.reply(400, {'error': str(error)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description='抽帧人工核对：本机浏览器显示，自动保存和输出量化报告')
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, help='核对目录；默认在录像旁建立同名 _review 目录')
    parser.add_argument('--predictions', type=Path, help='算法比较目录下的 adaptive/ 或 baseline/，读取其中 tracks.csv')
    parser.add_argument('--sample-plan', type=Path, help='原 annotations.json；只复制抽样计划，不复制判断或中心')
    parser.add_argument('--require-centers', action='store_true', default=None, help='所有可见抽样点标完中心才算整体完成')
    parser.add_argument('--per-phase', type=int, help='各阶段随机抽帧数，首次默认 10')
    parser.add_argument('--seed', type=int, help='随机种子，首次默认 42')
    parser.add_argument('--frames', help='手选 record_index，例如 5,20,100；结果只代表这些帧')
    parser.add_argument('--phase-spec', type=Path, help='已核对的图像边界 JSON；按时间分层抽样，默认 5/20/5')
    parser.add_argument('--start-seconds', type=float, help='排除开头指定秒数；首次默认 0')
    parser.add_argument('--port', type=int, default=8765, help='本机端口；0 自动选择空闲端口')
    parser.add_argument('--prepare-only', action='store_true', help='只创建/验证抽帧计划并更新报告，不启动网页')
    args = parser.parse_args()
    recording = args.recording.resolve()
    suffix = '_review_' + args.predictions.resolve().name if args.predictions else '_review'
    output = args.output.resolve() if args.output else recording.with_name(recording.name + suffix)
    if output == recording or output.is_relative_to(recording):
        parser.error('核对输出必须位于原记录目录之外')
    if args.predictions:
        old = recording.with_name(recording.name + '_review')
        protected = [old, args.predictions.resolve().parent]
        if args.sample_plan:
            protected.append(args.sample_plan.resolve().parent)
        if any(output == p or output.is_relative_to(p) for p in protected):
            parser.error('新标注必须与原标注、算法结果分开保存')
    frames = [int(part.strip()) for part in args.frames.split(',')] if args.frames is not None else None
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('该核对目录已由另一个进程打开；请先关闭原进程')
        print('正在检查记录完整性和加载抽帧计划……', flush=True)
        session = ReviewSession(recording, output, per_phase=args.per_phase, seed=args.seed,
                                frames=frames, start_seconds=args.start_seconds,
                                phase_spec=json.loads(args.phase_spec.read_text(encoding='utf-8')) if args.phase_spec else None,
                                predictions=args.predictions, sample_plan=args.sample_plan,
                                require_centers=args.require_centers)
        print(f"抽取 {len(session.state['plan']['selected'])} 帧，共 {len(session.rows())} 个点帧。输出：{output}", flush=True)
        if args.prepare_only:
            print((output / 'report.txt').read_text(encoding='utf-8'))
            return
        images = ReviewImages(session)
        token = secrets.token_urlsafe(24)
        with HTTPServer(('127.0.0.1', args.port), handler_for(session, images, token)) as server:
            print(f'在本机浏览器打开：http://localhost:{server.server_port}/{token}/', flush=True)
            print('每次判断即时保存；最后一个点核对完成后自动输出报告。Ctrl+C 停止；相同命令可继续。', flush=True)
            server.serve_forever()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n已退出，已提交的核对结果保留。')
    except (OSError, ValueError, KeyError, AssertionError, cv2.error) as error:
        print(f'核对工具错误：{error}', file=sys.stderr)
        sys.exit(1)
