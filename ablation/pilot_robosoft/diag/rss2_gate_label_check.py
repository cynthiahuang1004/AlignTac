"""Label-level check of the render-error gate (no test frame used): kept vs gated aligned labels of the session-1 pool against
the corrected kinematic labels (real_filtered_kin). Depth IoU here: masks at 10 % of the GT peak (not the paper metric).
usage: python ablation/pilot_robosoft/diag/rss2_gate_label_check.py 10 25 50 100"""
import glob,json,math,os.path as osp,sys,numpy as np
G='/media/hdd/ihsuan/gs_blender'
def run(root, gtroot):
    out={'kept':[], 'gated':[]}
    for pj in glob.glob(f'{G}/{root}/*/session_*/sensor_0000/raw_data/*_pose.json'):
        d=json.load(open(pj)); grp='kept' if d.get('rc') else 'gated' if d.get('rc_pose') else None
        if grp is None: continue
        rel=pj.split(root+'/')[1]; gp=f'{G}/{gtroot}/{rel}'
        if not osp.exists(gp): continue
        g=json.load(open(gp))
        dr=abs((math.degrees(d['rotation_euler'][2]-g['rotation_euler'][2])+180)%360-180)
        dt=(abs(d['sample_x']-g['sample_x'])+abs(d['sample_y']-g['sample_y']))/2*1e3
        ld=np.load(pj.replace('_pose.json','_gt.npy')); gd=np.load(gp.replace('_pose.json','_gt.npy'))
        if ld.shape!=gd.shape: iou=np.nan; mae=np.nan
        else:
            th=0.1*max(gd.max(),1e-9); a=ld>th; b=gd>th
            iou=(a&b).sum()/max((a|b).sum(),1); mae=np.abs(ld-gd)[a|b].mean()/max(gd.max(),1e-9)
        out[grp].append((dr,dt,iou,mae,d['render_err']))
    for k,v in out.items():
        v=np.array(v); print(f"{root:28s} {k:6s} n={len(v)} rot {v[:,0].mean():.2f} (med {np.median(v[:,0]):.2f}) trans {v[:,1].mean():.2f}mm  depth IoU {np.nanmean(v[:,2]):.3f}  relMAE {np.nanmean(v[:,3]):.3f}  >5deg {np.mean(v[:,0]>5)*100:.1f}%")
    a=np.array(out['kept']+out['gated'])
    from scipy.stats import spearmanr
    print('   spearman(render_err, IoU) =',round(spearmanr(a[:,4],a[:,2],nan_policy='omit')[0],3), ' (render_err, trans) =',round(spearmanr(a[:,4],a[:,1])[0],3))
for K in sys.argv[1:]: run(f'real_pseudo_kin_k{K}_alg','real_filtered_kin')
