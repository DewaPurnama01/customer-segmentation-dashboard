"""Evaluasi Hindi pada dataset asli dan CSV terbaru Chandra.
Jalankan dari direktori paket: python analisis_hindi.py
Output reproduksi tidak menimpa CSV sumber. Pendidikan diuji terpisah.
"""
from pathlib import Path
from itertools import product, combinations
import json, hashlib, platform, time
import numpy as np
import pandas as pd
import sklearn,joblib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,davies_bouldin_score,adjusted_rand_score,pairwise_distances
from threadpoolctl import threadpool_limits
from model_chandra import prepare,FEATURES,PARAMS,FIN,BIN
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'; O=ROOT/'hasil'; G=ROOT/'grafik'
O.mkdir(exist_ok=True);G.mkdir(exist_ok=True)

def audit():
    df=pd.read_csv(D/'Bank_Personal_Loan_Modelling.csv')
    r=pd.read_csv(D/'eksperimen_1080.csv');s=pd.read_csv(D/'ringkasan_108.csv')
    expected=set(product(FEATURES,['P1','P2','P3'],range(2,11),range(10)))
    assert set(map(tuple,r[['fs','pp','k','seed']].to_numpy()))==expected
    assert len(r)==1080 and not r.duplicated(['fs','pp','k','seed']).any()
    assert len(s)==108 and not s.duplicated(['fs','pp','k']).any()
    assert df.shape==(5000,14) and df.ID.is_unique and df.notna().all().all()
    agg=r.groupby(['fs','pp','k']).agg(silhouette_mean=('silhouette','mean'),silhouette_std=('silhouette','std'),dbi_mean=('dbi','mean'),dbi_std=('dbi','std'),inertia_mean=('inertia','mean'),inertia_std=('inertia','std'),min_cluster=('min_cluster','min'),runs=('seed','count')).reset_index()
    merged=s.merge(agg,on=['fs','pp','k'],suffixes=('_sumber','_ulang'),validate='one_to_one')
    audit_rows=[]
    for c in agg.columns[3:]:
        delta=(merged[c+'_sumber']-merged[c+'_ulang']).abs()
        assert np.allclose(merged[c+'_sumber'],merged[c+'_ulang'],atol=1e-9,rtol=1e-10)
        audit_rows.append({'kolom':c,'selisih_maksimum':delta.max(),'sesuai':True})
    pd.DataFrame(audit_rows).to_csv(O/'audit_agregasi.csv',index=False)
    s['min_cluster_pct']=s.min_cluster/len(df)*100;s['peringatan_cluster_kecil']=s.min_cluster_pct<5
    s.to_csv(O/'ringkasan_108_dengan_catatan.csv',index=False)
    manifest={'dataset_sha256':hashlib.sha256((D/'Bank_Personal_Loan_Modelling.csv').read_bytes()).hexdigest(),
              'sources_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in D.glob('*.csv')},
              'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,
              'params':PARAMS,'main_rows':len(r),'summary_rows':len(s),'small_cluster_configs':int(s.peringatan_cluster_kecil.sum()),
              'silhouette':'Full Euclidean on all 5000 observations; pairwise matrix cached per FS/PP.',
              'source_policy':'CSV terbaru adalah acuan. Reproduksi terpisah; perbedaan numerik dilaporkan.'}
    (O/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return df,r,s

def profiling(df,labels,fs,pp,k,seed,tag):
    data=df.copy();data['Cluster']=labels
    data.to_csv(O/f'segmentasi_{tag}.csv',index=False)
    numeric=FEATURES['FS4']
    means=data.groupby('Cluster')[numeric].mean().add_suffix('_mean')
    medians=data.groupby('Cluster')[numeric].median().add_suffix('_median')
    sizes=data.groupby('Cluster').size().rename('n').to_frame();sizes['pct']=sizes.n/len(df)*100
    profile=sizes.join(means).join(medians);profile.insert(0,'config',tag)
    profile.to_csv(O/f'profil_{tag}.csv')
    return profile.reset_index()

def verify_main(df,r,s):
    rows=[];ari_rows=[];elbows=[];preprocessing=[];labels_all={}; profiles=[]
    shortlist=[('FS1','P1',2),('FS1','P1',3),('FS1','P2',3),('FS1','P3',6),('FS1','P3',9)]
    with threadpool_limits(limits=1):
      for fs,pp in product(FEATURES,['P1','P2','P3']):
        X,scaler=prepare(df,fs,pp);a=X.to_numpy()
        for col in set(BIN)&set(X.columns):np.testing.assert_array_equal(X[col],df[col])
        np.savez_compressed(O/f'input_{fs}_{pp}.npz',X=a,ids=df.ID.to_numpy(),features=np.array(X.columns,dtype=str))
        joblib.dump({'scaler':scaler,'features':list(X.columns),'fs':fs,'pp':pp},O/f'preprocessing_{fs}_{pp}.joblib')
        preprocessing.append({'fs':fs,'pp':pp,'n_rows':len(a),'n_features':a.shape[1],'finite':bool(np.isfinite(a).all())})
        dist=pairwise_distances(a);np.fill_diagonal(dist,0)
        one=KMeans(n_clusters=1,random_state=0,**PARAMS).fit(a)
        elbows.append(dict(fs=fs,pp=pp,k=1,inertia_mean=one.inertia_))
        for k in range(2,11):
          labels_list=[]
          source_row=s.query('fs==@fs and pp==@pp and k==@k').iloc[0]
          repseed=int(source_row.representative_seed)
          for seed in range(10):
            t=time.perf_counter();model=KMeans(n_clusters=k,random_state=seed,**PARAMS).fit(a)
            labels=model.labels_;sizes=np.bincount(labels,minlength=k)
            rows.append(dict(fs=fs,pp=pp,k=k,seed=seed,inertia=model.inertia_,silhouette=silhouette_score(dist,labels,metric='precomputed'),dbi=davies_bouldin_score(a,labels),min_cluster=int(sizes.min()),max_cluster=int(sizes.max()),iterations=model.n_iter_))
            labels_list.append(labels.copy());labels_all[f'{fs}_{pp}_k{k}_s{seed}']=labels.astype(np.int16)
            if seed==repseed:
              pd.DataFrame({'ID':df.ID,'Cluster':labels}).to_csv(O/f'labels_{fs}_{pp}_k{k}.csv',index=False)
              if (fs,pp,k) in shortlist:
                tag=f'{fs}_{pp}_k{k}_s{seed}'
                profiles.append(profiling(df,labels,fs,pp,k,seed,tag))
                pd.DataFrame(model.cluster_centers_,columns=X.columns).to_csv(O/f'centroid_scaled_{tag}.csv',index_label='Cluster')
              if (fs,pp,k)==('FS1','P2',3):
                joblib.dump({'model':model,'scaler':scaler,'features':list(X.columns),'fs':fs,'pp':pp,'k':k,'seed':seed,'education':False},O/'model_final_FS1_P2_K3.joblib')
          ari=[adjusted_rand_score(u,v) for u,v in combinations(labels_list,2)]
          ari_rows.append(dict(fs=fs,pp=pp,k=k,ari_mean=np.mean(ari),ari_min=np.min(ari)))
        pd.DataFrame(rows).to_csv(O/'reproduksi_1080.csv',index=False)
        print(f'Verifikasi {fs}/{pp}: {len(rows)}/1080',flush=True)
        del dist
    pd.DataFrame(preprocessing).to_csv(O/'audit_12_preprocessing.csv',index=False)
    np.savez_compressed(O/'labels_semua_seed.npz',ID=df.ID.to_numpy(),**labels_all)
    pd.concat(profiles,ignore_index=True).to_csv(O/'profil_lima_kandidat.csv',index=False)
    rr=pd.DataFrame(rows); cmp=r.merge(rr,on=['fs','pp','k','seed'],suffixes=('_sumber','_ulang'),validate='one_to_one')
    metrics=['inertia','silhouette','dbi','min_cluster','max_cluster','iterations']
    cmp['cocok_semua']=True
    for col in metrics:
        cmp[col+'_selisih']=cmp[col+'_ulang']-cmp[col+'_sumber']
        cmp['cocok_semua'] &= np.isclose(cmp[col+'_ulang'],cmp[col+'_sumber'],atol=1e-8,rtol=1e-9)
    cmp.to_csv(O/'audit_reproduksi_1080.csv',index=False)
    ar=pd.DataFrame(ari_rows);ac=s[['fs','pp','k','ari_mean','ari_min']].merge(ar,on=['fs','pp','k'],suffixes=('_sumber','_ulang'))
    for c in ['ari_mean','ari_min']:ac[c+'_selisih']=ac[c+'_ulang']-ac[c+'_sumber']
    ac.to_csv(O/'audit_ari_108.csv',index=False)
    elbow=pd.concat([pd.DataFrame(elbows),s[['fs','pp','k','inertia_mean']]],ignore_index=True).sort_values(['fs','pp','k'])
    elbow['penurunan_pct']=-elbow.groupby(['fs','pp']).inertia_mean.pct_change()*100
    elbow.to_csv(O/'elbow_k1_k10.csv',index=False)
    print('Baris cocok:',int(cmp.cocok_semua.sum()),'/1080',flush=True)
    return rr,ar,elbow

def education_sensitivity(df,s):
    # FS1/P2 terpilih; Education one-hot 3 kolom, tanpa scaling dan tanpa drop-first.
    x,scaler=prepare(df,'FS1','P2');base=x.to_numpy()
    edu=pd.get_dummies(pd.Categorical(df.Education,categories=[1,2,3]),prefix='Education',dtype=float)
    a=np.column_stack([base,edu.to_numpy()]);features=list(x.columns)+list(edu.columns)
    rows=[];summary=[];profiles=[];all_labels={}
    saved=np.load(O/'labels_semua_seed.npz',allow_pickle=False)
    with threadpool_limits(limits=1):
      dist=pairwise_distances(a);np.fill_diagonal(dist,0)
      reference_dist=pairwise_distances(base);np.fill_diagonal(reference_dist,0)
      k1=KMeans(n_clusters=1,random_state=0,**PARAMS).fit(a).inertia_
      for k in range(2,11):
        ll=[];best=None
        for seed in range(10):
          model=KMeans(n_clusters=k,random_state=seed,**PARAMS).fit(a);labels=model.labels_;sz=np.bincount(labels,minlength=k)
          rows.append(dict(fs='FS1',pp='P2',k=k,seed=seed,inertia=model.inertia_,silhouette=silhouette_score(dist,labels,metric='precomputed'),dbi=davies_bouldin_score(a,labels),min_cluster=int(sz.min()),
                           silhouette_common_financial=silhouette_score(reference_dist,labels,metric='precomputed'),
                           dbi_common_financial=davies_bouldin_score(base,labels)))
          ll.append(labels.copy());all_labels[f'k{k}_s{seed}']=labels.astype(np.int16)
          if best is None or model.inertia_<best[0]:best=(model.inertia_,seed,labels.copy(),model)
        ari=[adjusted_rand_score(u,v) for u,v in combinations(ll,2)]
        src=s.query("fs=='FS1' and pp=='P2' and k==@k").iloc[0]
        source_labels=saved[f'FS1_P2_k{k}_s{int(src.representative_seed)}']
        summary.append(dict(k=k,ari_mean=np.mean(ari),ari_min=np.min(ari),representative_seed=best[1],ari_vs_without_education=adjusted_rand_score(source_labels,best[2])))
        if k==3:
          tag=f'FS1_P2_Education_k3_s{best[1]}'
          profiles.append(profiling(df,best[2],'FS1','P2',3,best[1],tag))
          pd.crosstab(pd.Series(best[2],name='Cluster'),df.Education,normalize='index').to_csv(O/'komposisi_education_k3.csv')
        print(f'Education K={k}: {len(rows)}/90',flush=True)
    er=pd.DataFrame(rows);es=er.groupby('k').agg(silhouette_mean=('silhouette','mean'),silhouette_std=('silhouette','std'),dbi_mean=('dbi','mean'),dbi_std=('dbi','std'),inertia_mean=('inertia','mean'),inertia_std=('inertia','std'),min_cluster=('min_cluster','min'),runs=('seed','count'),silhouette_common_financial=('silhouette_common_financial','mean'),dbi_common_financial=('dbi_common_financial','mean')).reset_index().merge(pd.DataFrame(summary),on='k')
    er.to_csv(O/'education_90.csv',index=False);es.to_csv(O/'education_ringkasan_9.csv',index=False)
    np.savez_compressed(O/'education_labels_semua_seed.npz',ID=df.ID.to_numpy(),**all_labels)
    comparison=s.query("fs=='FS1' and pp=='P2'").merge(es,on='k',suffixes=('_tanpa','_dengan'))
    comparison.to_csv(O/'education_perbandingan.csv',index=False)
    (O/'education_k1.json').write_text(json.dumps({'inertia_k1':k1}))
    saved.close()
    return er,es,comparison

def plots(s,elbow,comparison):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'P1':'#3264a8','P2':'#1c876b','P3':'#a56b25'}
    for metric,title in [('inertia_mean','Inertia'),('silhouette_mean','Silhouette'),('dbi_mean','Davies–Bouldin')]:
      fig,axes=plt.subplots(2,2,figsize=(11,7))
      for fs,ax in zip(FEATURES,axes.flat):
        src=elbow if metric=='inertia_mean' else s
        for pp in ['P1','P2','P3']:
          g=src.query('fs==@fs and pp==@pp').sort_values('k');ax.plot(g.k,g[metric],marker='o',label=pp,color=colors[pp])
        ax.set_title(fs);ax.set_xlabel('K');ax.set_ylabel(title);ax.legend();ax.grid(alpha=.2)
      fig.suptitle(title+' per feature set dan preprocessing');fig.tight_layout();fig.savefig(G/f'{metric}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for ax,metric,title in zip(axes,['silhouette_mean','dbi_mean','min_cluster'],['Silhouette','DBI','Anggota cluster terkecil']):
      for suffix,label,color in [('tanpa','Tanpa Education','#1c876b'),('dengan','Dengan Education','#a56b25')]:
        ax.plot(comparison.k,comparison[metric+'_'+suffix],marker='o',label=label,color=color)
      ax.set_title(title);ax.set_xlabel('K');ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Sensitivitas Education pada FS1 / P2');fig.tight_layout();fig.savefig(G/'education.png',dpi=160);plt.close(fig)
    data=pd.read_csv(O/'segmentasi_FS1_P2_k3_s2.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    palette=['#3264a8','#1c876b','#a56b25']
    for c,g in data.groupby('Cluster'):
      for ax,y in zip(axes,['CCAvg','Mortgage']):ax.scatter(g.Income,g[y],s=9,alpha=.4,color=palette[c],label=f'C{c}')
    for ax,y in zip(axes,['CCAvg','Mortgage']):ax.set_xlabel('Income (ribu USD/tahun)');ax.set_ylabel(y+' (ribu USD'+('/bulan)' if y=='CCAvg' else ')'));ax.legend()
    fig.suptitle('Profil FS1 / P2 / K3 pada nilai asli — proyeksi dua fitur');fig.tight_layout();fig.savefig(G/'segmentasi_final.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    df,r,s=audit();rr,ar,elbow=verify_main(df,r,s);er,es,comparison=education_sensitivity(df,s);plots(s,elbow,comparison)
    print('SELESAI: audit 1080, 12 preprocessing, Elbow, profil, 90 Education, grafik.',flush=True)
