"""Build a read-only, source-verified three-page research presentation.

Run with system python3 (matplotlib installed). Image preprocessing is delegated
into the project's virtual environment; no tracking or annotation is changed.
"""
import argparse
import collections
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/experiments/results/adaptive_reviewed_20261212_corrected'
COMPARE = ROOT / 'docs/experiments/results/adaptive_development_20261211_b31_c5'
IDS = ('DS01-1', 'DS01-2', 'P01-1', 'P01-2')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def extract(output):
    import copy
    import tempfile
    import cv2
    import numpy as np
    import yaml
    sys.path.insert(0, str(ROOT))
    from utils.sensor_io import FramePreprocessor, SensorConfig

    examples = []
    for ident in ('DS01-1', 'P01-1'):
        comparison = read_json(SOURCE / ident / 'comparison_snapshot.json')
        rec = Path(comparison['recording'])
        before = rows(SOURCE / ident / 'baseline_review_rows.csv')
        after = rows(SOURCE / ident / 'adaptive_review_rows.csv')
        by_key = {(int(r['record_index']), int(r['marker_id'])): r for r in after}
        gains = collections.Counter()
        for r in before:
            key = int(r['record_index']), int(r['marker_id'])
            if r['phase'] == '干扰1':
                gains[key[0]] += int(r['label'] == 'missed' and by_key[key]['label'] == 'correct')
        index = min(gains, key=lambda i: (-gains[i], i))
        frames = rows(rec / 'frames.csv')
        meta = read_json(rec / 'metadata.json')
        cfg = copy.deepcopy(meta['config'])
        cfg['tracking']['reference_path'] = str(rec / 'reference.npz')
        if cfg['camera']['undistort']:
            cfg['intrinsics_path'] = str(rec / 'intrinsics.yaml')
        with tempfile.TemporaryDirectory() as temp:
            config_path = Path(temp) / 'config.yaml'
            config_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            pre = FramePreprocessor(SensorConfig(config_path))
        assert pre.geometry == meta['geometry']
        raw_path = rec / frames[index]['raw_file']
        assert sha(raw_path) == comparison['source_sha256'][frames[index]['raw_file']]
        image = pre(cv2.imread(str(raw_path)))
        assert cv2.imwrite(str(output / f'{ident}_frame_{index}.png'), image)
        ref = np.load(rec / 'reference_px.npy', allow_pickle=False)
        selected = {method: [r for r in rs if int(r['record_index']) == index]
                    for method, rs in [('baseline', before), ('adaptive', after)]}
        assert all(len(v) == 20 for v in selected.values())
        examples.append({'id': ident, 'record_index': index, 'elapsed_s': float(frames[index]['elapsed_s']),
                         'image': f'{ident}_frame_{index}.png', 'raw_image_sha256': sha(raw_path),
                         'raw_image': str(raw_path.relative_to(ROOT)),
                         'selection': 'Maximum missed-to-correct count among reviewed intervention frames; earliest tie. Illustrative failure case, not a typical frame.',
                         'improved_point_frames': gains[index], 'tracks': selected,
                         'crop': [max(0, float(ref[:,0].min())-75), min(image.shape[1],float(ref[:,0].max())+75),
                                  min(image.shape[0],float(ref[:,1].max())+75), max(0,float(ref[:,1].min())-75)]})
    write_json(output / 'examples.json', examples)


def build(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.patheffects as pe
    import numpy as np

    font = Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if not font.exists():
        raise FileNotFoundError('Chinese font missing: ' + str(font))
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':12, 'axes.unicode_minus':False, 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.titleweight':'bold', 'axes.titlepad':12, 'savefig.dpi':170})
    original, adaptive, ink = '#C66B39', '#07857D', '#172B41'
    muted, bg = '#55687A', '#F4F7FA'
    summary = read_json(SOURCE / 'summary.json')
    lookup = {(r['id'],r['method'],r['scope']):r for r in summary['metrics']}
    group = {(r['group'],r['method'],r['scope']):r for r in summary['groups']}
    examples = read_json(output / 'examples.json')
    holdout = ROOT / 'docs/experiments/results/adaptive_holdout_20261212_b31_c5'
    frozen = read_json(holdout / 'freeze.json')
    complete = 0
    review_status = []
    for record in frozen['records']:
        path = ROOT / 'data/standalone/recordings' / (record['recording'] + '_review_adaptive_b31_c5') / 'report.json'
        report = read_json(path)
        done = bool(report['review_complete'])
        complete += done
        review_status.append({'id':record['id'],'complete':done,'report_sha256':sha(path)})
    write_json(output / 'holdout_status_snapshot.json', review_status)

    def page(title, sub, number):
        fig = plt.figure(figsize=(16,9), facecolor=bg)
        fig.text(.045,.941,title,fontsize=25,weight='bold',color=ink)
        fig.text(.045,.902,sub,fontsize=12,color=muted)
        fig.text(.045,.025,'TacThru 标记点追踪 · 阶段汇报 · 2026-12-12',fontsize=10,color=muted)
        fig.text(.95,.025,f'{number} / 3',ha='right',fontsize=10,color=muted)
        return fig

    def box(fig, x,y,w,h,title,body,color=adaptive):
        fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',
                      transform=fig.transFigure,facecolor='white',edgecolor='#D9E2EC',zorder=0))
        fig.text(x+.012,y+h-.043,title,color=color,fontsize=15,weight='bold',va='top')
        fig.text(x+.012,y+h-.092,body,color=ink,fontsize=12,va='top',linespacing=1.7)

    def bars(ax, field, scale=1, fmt='.2f', ylim=None):
        x=np.arange(4); w=.34
        for method,offset,color,label in [('baseline',-w/2,original,'原方法'),('adaptive',w/2,adaptive,'自适应阈值')]:
            values=[lookup[i,method,'intervention'][field]*scale for i in IDS]
            rects=ax.bar(x+offset,values,w,color=color,label=label,zorder=3)
            ax.bar_label(rects,labels=[format(v,fmt) for v in values],padding=4,fontsize=10)
        ax.set_xticks(x,IDS);ax.grid(axis='y',alpha=.17,zorder=0);ax.set_axisbelow(True)
        if ylim: ax.set_ylim(*ylim)
        ax.tick_params(axis='x',labelsize=10)

    pdf_path=output/'TacThru_阶段汇报_2026-12-12.pdf'
    with PdfPages(pdf_path) as pdf:
        fig=page('局部自适应阈值：明显减少干扰下的漏跟',
                 '已验证范围：4 段开发录像，原/新同图像、同参考点、同追踪初始状态、同一批人工抽样帧。',1)
        box(fig,.045,.69,.275,.165,'01 采集与实验记录','13 段正式录像：基线 3 + 阴影 5 + 按压 5\n保存原始 PNG、逐帧轨迹、配置与操作事件')
        box(fig,.362,.69,.275,.165,'02 可复现评估','图像边界校正；干扰前/中/后抽样 5/20/5\n网页核对、断点保存、全帧自动指标、结果归档')
        box(fig,.679,.69,.275,.165,'03 算法与验证','局部阈值 31×31、C=5；匹配与滤波沿用\n4 段完成核对；6 段留出已生成算法输出')
        ax=fig.add_axes([.075,.225,.40,.365],facecolor='white')
        bars(ax,'human_correct_rate',100,ylim=(0,115))
        ax.set_title('干扰期人工抽样正确率 ↑',loc='left',fontsize=16);ax.set_ylabel('正确点帧 / 可判断可见点帧（%）',fontsize=11)
        ax.legend(loc='upper left',bbox_to_anchor=(0,1.01),ncol=2,fontsize=10,frameon=False)
        ax=fig.add_axes([.57,.225,.37,.365],facecolor='white')
        bars(ax,'max_single_marker_loss_s',fmt='.3f',ylim=(0,16))
        ax.set_title('干扰期最长单点程序丢失 ↓',loc='left',fontsize=16);ax.set_ylabel('持续时间（秒）',fontsize=11)
        fig.text(.065,.635,'只改检测预处理：原 TOZERO/归一化 → 局部自适应二值图；当前比较的是整个预处理方案。',color=muted,fontsize=11)
        fig.text(.055,.136,'阴影：84.375% → 100%     按压：58.625% → 99.5%     干扰期 456 个漏跟点帧中 452 个被正确跟踪',
                 fontsize=15,weight='bold',color=adaptive)
        fig.text(.055,.088,'人工：每段干扰期 20 帧 × 20 点，两种方法均未在这些样本中发现错跟；每组仅 2 段开发录像。\n'
                 f'留出新算法核对完成 {complete}/6；程序有效不等于真实正确，中心定位距离仅作辅助指标。',fontsize=11,color=muted,linespacing=1.6)
        pdf.savefig(fig);fig.savefig(output/'01_研究流程与指标.png');plt.close(fig)

        fig=page('同一帧看改善，整段曲线看连续性',
                 '左/中：同一原始帧、相同裁剪范围；绿圈 = 程序有效，红叉 = 无效时保留的位置，不代表真实中心。',2)
        for row,ex in enumerate(examples):
            ident=ex['id']; y=.515 if row==0 else .14
            image=plt.imread(output/ex['image'])
            for col,method in enumerate(('baseline','adaptive')):
                ax=fig.add_axes([.05+col*.285,y,.26,.285])
                ax.imshow(image)
                for r in ex['tracks'][method]:
                    valid=r['valid']=='True';x=float(r['x_px']);yy=float(r['y_px'])
                    ax.plot(x,yy,marker='o' if valid else 'x',markersize=8,
                            markerfacecolor='none',markeredgecolor='#29E175' if valid else '#FF4C60',markeredgewidth=1.7)
                    ax.text(x+4,yy-4,r['marker_id'],fontsize=7,color='white',
                            path_effects=[pe.withStroke(linewidth=1.5,foreground='black')])
                left,right,bottom,top=ex['crop'];ax.set_xlim(left,right);ax.set_ylim(bottom,top);ax.axis('off')
                labels=collections.Counter(r['label'] for r in ex['tracks'][method])
                ax.set_title(f'{"原方法" if method=="baseline" else "自适应阈值"}：人工正确 {labels["correct"]}/20，漏跟 {labels["missed"]}',fontsize=13,color=original if method=='baseline' else adaptive)
            ax=fig.add_axes([.67,y+.035,.275,.25],facecolor='white')
            comp=read_json(COMPARE/ident/'comparison.json')
            for method,color,label in [('baseline',original,'原方法'),('adaptive',adaptive,'自适应阈值')]:
                rs=rows(COMPARE/ident/method/'frames.csv')
                t=np.array([float(r['elapsed_s']) for r in rs]);v=[int(r['valid_count']) for r in rs]
                ax.plot(t,v,color=color,lw=1.6,label=label)
            spec=comp['visual_phase_spec'];a,b=spec['start_index'],spec['end_index']
            ax.axvspan(t[a],t[b],color='#C7D6E5',alpha=.4,zorder=0)
            ax.axvline(ex['elapsed_s'],ls=':',color=ink,lw=1)
            ax.set_ylim(-.7,21.5);ax.set_yticks([0,5,10,15,20]);ax.set_xlabel('录像时间（秒）',fontsize=10)
            ax.set_ylabel('程序有效点数 / 20',fontsize=10);ax.grid(alpha=.15)
            ax.set_title('整段输出：阴影区为干扰阶段',fontsize=12)
            if row==0: ax.legend(loc='lower left',fontsize=9,frameon=False)
            label='动态阴影' if ident.startswith('DS') else '手指操作'
            fig.text(.05,y+.335,f'{label} · {ident} · record_index {ex["record_index"]} · {ex["elapsed_s"]:.2f} 秒',fontsize=13,weight='bold',color=ink)
        fig.text(.05,.067,'选帧规则：各示例录像中，选人工抽样里“漏跟→正确”最多的干扰帧（并列取最早）；用于展示失效机制，不代表平均效果。',fontsize=10,color=muted)
        pdf.savefig(fig);fig.savefig(output/'02_同帧追踪与时间曲线.png');plt.close(fig)

        fig=page('追踪改善有计算代价：每帧增加约 4–6 ms',
                 '同环境离线 3 轮计时；OpenCV 单线程；两种方法每帧/每轮交替运行。未重新采集图像，未修改相机参数。',3)
        ax=fig.add_axes([.07,.43,.52,.37],facecolor='white')
        x=np.arange(4);w=.34
        for method,off,color,label in [('baseline',-w/2,original,'原方法'),('adaptive',w/2,adaptive,'自适应阈值')]:
            vals=[lookup[i,method,'whole']['whole_clip_offline_tracking_ms_mean'] for i in IDS]
            p95=[lookup[i,method,'whole']['whole_clip_offline_tracking_ms_p95'] for i in IDS]
            rect=ax.bar(x+off,vals,w,color=color,label=label,zorder=3)
            for bar,value in zip(rect,vals):
                ax.text(bar.get_x()+bar.get_width()/2,value-.15,f'{value:.2f}',
                        ha='center',va='top',fontsize=11,color='white',weight='bold')
            ax.scatter(x+off,p95,marker='_',s=250,color=ink,zorder=4)
        ax.set_xticks(x,IDS);ax.set_ylim(0,11.5);ax.set_ylabel('检测 + 匹配 + 滤波（ms/帧）')
        ax.set_title('柱高为平均耗时；黑色短线为 P95',loc='left',fontsize=15)
        ax.legend(ncol=2,loc='upper left',frameon=False,fontsize=10);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        lines=[]
        for key,name in [('DS01','阴影'),('P01','按压')]:
            old=group[key,'baseline','intervention'];new=group[key,'adaptive','intervention']
            a=old['whole_clip_offline_tracking_ms_mean_mean'];b=new['whole_clip_offline_tracking_ms_mean_mean']
            lines.extend([f'{name}（2 段等权平均）',f'  {a:.2f} → {b:.2f} ms/帧',f'  增加 {b-a:.2f} ms，约 {b/a:.2f} 倍',''])
        box(fig,.65,.45,.29,.36,'增加了多少开销？','\n'.join(lines).rstrip())
        box(fig,.05,.125,.43,.225,'当前可以得出的结论',
            '开发录像：主要改善是减少漏跟、缩短连续丢失。\n已核对样本未见新增错跟；按压仍残留少量漏跟。\n未证明定位精度提高，也未证明实时采集帧率提高。')
        box(fig,.53,.125,.41,.225,'下一阶段',
            f'六段留出人工核对：已完成 {complete}/6，完成后汇总。\n补查正常基线下的新算法表现。\n大位移/较快运动作为扩展；出现关联失败再试光流。')
        fig.text(.05,.072,'计时不含 PNG 解码、相机读写、界面与结果保存；包含共享预处理后，两组新方法均值为 8.70 / 10.14 ms。',fontsize=10,color=muted)
        pdf.savefig(fig);fig.savefig(output/'03_时间开销与后续计划.png');plt.close(fig)

    selected_rows=[lookup[i,m,'intervention'] for i in IDS for m in ('baseline','adaptive')]
    with (output/'plotted_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(selected_rows[0]));writer.writeheader();writer.writerows(selected_rows)
    source_paths=[SOURCE/'summary.json',SOURCE/'artifact_sha256.json',holdout/'freeze.json']
    for ident in IDS:
        source_paths.extend([SOURCE/ident/'baseline_review_rows.csv',SOURCE/ident/'adaptive_review_rows.csv',COMPARE/ident/'comparison.json'])
    for ident in ('DS01-1','P01-1'):
        source_paths.extend(COMPARE/ident/m/'frames.csv' for m in ('baseline','adaptive'))
    write_json(output/'provenance.json',{'date':'2026-12-12','scope':'four development recordings; no final held-out claim',
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths},
        'plot_script_sha256':sha(Path(__file__)), 'timing_scope':'whole clip mean/P95 from archived 3-repeat paired benchmark',
        'human_scope':'intervention sampled frames, 400 point-frames per recording per method',
        'note':'baseline example positions from original recorded outputs; adaptive from offline replay; timeline from paired offline replay.'})
    print(pdf_path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'docs/experiments/results/progress_visuals_20261212')
    parser.add_argument('--extract-only',action='store_true')
    args=parser.parse_args();output=args.output.resolve()
    if args.extract_only:
        extract(output);return
    if output.exists():
        raise ValueError('Output exists; use a new directory to preserve the previous report.')
    for name,digest in read_json(SOURCE/'artifact_sha256.json').items():
        assert sha(SOURCE/name)==digest,name
    output.mkdir(parents=True)
    subprocess.run([str(ROOT/'.venv/bin/python'),str(Path(__file__).resolve()),'--extract-only','--output',str(output)],check=True)
    build(output)


if __name__=='__main__':
    main()
