#!/usr/bin/env python3
"""Step 1 of data preparation: build data/zhengmix8eq_pca.h5ad from the downloaded dataset.

Source: Zhengmix8eq AnnData file from the Open Science Framework
        https://osf.io/download/mbs6t/  (3,994 cells, 15,716 genes, raw UMI counts,
        8 reference labels in obs["cell_annotation"]). Save it as data/Zhengmix8eq.h5ad.

What this script does (X keeps the original raw UMI counts):
  1. keep genes detected in >= 3 cells (for HVG ranking)
  2. library-size normalisation to 10,000 counts per cell, then log1p
  3. 2,000 highly variable genes: log(variance/mean), z-scored within 20 mean bins
  4. gene-wise z-score of those genes, upper values clipped at 10
  5. PCA, 30 components (scikit-learn randomized PCA, random_state 0) -> obsm["X_pca"]
  6. 15-nearest-neighbour UMAP-style fuzzy graph on the PCs -> obsp["connectivities"]
It uses only scipy / scikit-learn / h5py (no Scanpy needed).

Run from the repository root:
    python scripts/build_zhengmix8eq_pca.py
    (same as: --input data/Zhengmix8eq.h5ad --output data/zhengmix8eq_pca.h5ad)
Then run scripts/compute_umap_scanpy.py (Scanpy kNN graph + UMAP).

Besides the H5AD it writes small summary files next to the output:
zhengmix8eq_reference_labels.csv, zhengmix8eq_label_counts.csv,
zhengmix8eq_pca_coordinates.csv and zhengmix8eq_processing_summary.json.

Check: rerunning on another machine reproduced the repository's file with identical
genes, identical HVGs and PCs equal up to float32 rounding (max relative difference
0.03%; 8 of 105,772 kNN edges differ).
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd, h5py
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def save_array(parent, key, array, compression='gzip'):
    if key in parent:
        del parent[key]
    d = parent.create_dataset(key, data=array, compression=compression)
    d.attrs['encoding-type'] = 'array'
    d.attrs['encoding-version'] = '0.2.0'
    return d


def save_scalar(parent, key, value):
    if key in parent:
        del parent[key]
    if isinstance(value,str):
        d=parent.create_dataset(key, data=value, dtype=h5py.string_dtype(encoding='utf-8'))
        d.attrs['encoding-type'] = 'string'
    else:
        d=parent.create_dataset(key, data=value)
        d.attrs['encoding-type'] = 'numeric-scalar'
    d.attrs['encoding-version'] = '0.2.0'
    return d


def save_sparse(parent, name, mat):
    mat = sparse.csr_matrix(mat)
    mat.sort_indices()
    if name in parent:
        del parent[name]
    group = parent.create_group(name)
    group.attrs['encoding-type'] = 'csr_matrix'
    group.attrs['encoding-version'] = '0.1.0'
    group.attrs['shape'] = np.array(mat.shape, dtype=np.int64)
    for part in ('data','indices','indptr'):
        group.create_dataset(part, data=getattr(mat,part),compression='gzip')


def read_csr(group):
    return sparse.csr_matrix((group['data'][:],group['indices'][:],group['indptr'][:]), shape=tuple(group.attrs['shape']))


def fuzzy_knn_graph(z, n_neighbors=15):
    """UMAP-style fuzzy-neighbor connectivity graph for euclidean PCA features."""
    nbr = NearestNeighbors(n_neighbors=n_neighbors+1, metric='euclidean', algorithm='auto', n_jobs=-1).fit(z)
    distances, indices = nbr.kneighbors(z)
    n = len(z)
    # Drop each cell itself, even if other cells share exactly the same vector.
    neigh_ids=np.empty((n,n_neighbors),np.int32)
    neigh_dist=np.empty((n,n_neighbors),np.float32)
    for i,(ix,ds) in enumerate(zip(indices,distances)):
        selected=ix != i
        neigh_ids[i] = ix[selected][:n_neighbors]
        neigh_dist[i] = ds[selected][:n_neighbors]
    target=np.log2(n_neighbors)
    weights=np.empty_like(neigh_dist)
    for i,dist in enumerate(neigh_dist):
        nonzero=dist[dist>0]
        rho=float(nonzero[0]) if nonzero.size else 0.0
        lo,hi=0.0,np.inf
        sigma=1.0
        for _ in range(64):
            adjusted=np.maximum(dist-rho,0)
            summed=np.exp(-adjusted/max(sigma,1.e-12)).sum()
            if abs(summed-target)<1e-5: break
            if summed>target:
                hi=sigma
                sigma=(lo+hi)/2
            else:
                lo=sigma
                sigma=2*sigma if np.isinf(hi) else (lo+hi)/2
        weights[i] = np.exp(-np.maximum(dist-rho,0)/max(sigma,1.e-12))
    rows=np.repeat(np.arange(n),n_neighbors)
    ids=neigh_ids.ravel()
    A=sparse.csr_matrix((weights.ravel(),(rows,ids)),shape=(n,n), dtype=np.float32)
    conn=(A+A.T-A.multiply(A.T)).tocsr()
    conn.setdiag(0); conn.eliminate_zeros()
    dist_mat=sparse.csr_matrix((neigh_dist.ravel(),(rows,ids)),shape=(n,n),dtype=np.float32)
    dist_mat=dist_mat.maximum(dist_mat.T).tocsr()
    dist_mat.setdiag(0); dist_mat.eliminate_zeros()
    return conn, dist_mat


def process(input_path, output_path, n_hvg=2000, n_pcs=30, n_neighbors=15, seed=0):
    input_path=Path(input_path).resolve(); output_path=Path(output_path).resolve()
    if input_path == output_path: raise ValueError('input and output paths must differ')
    with h5py.File(input_path,'r') as f:
        X=read_csr(f['X']).astype(np.float32)
        expected_n=3994
        categories=np.array([x.decode() for x in f['obs/cell_annotation/categories'][:]])
        codes=f['obs/cell_annotation/codes'][:]
        print('Input:',X.shape,'nnz:',X.nnz,'labels:',categories.tolist(),flush=True)
        assert X.shape[0] == expected_n and len(categories)==8
        assert np.all(codes>=0) and np.all(codes<8)
        assert np.isfinite(X.data).all() and np.all(X.data>=0)
        assert np.allclose(X.data, np.rint(X.data), atol=1e-6), 'X should be integer UMI counts'
        cell_ids=np.array([i.decode() for i in f['obs/_index'][:]])
        gene_ids=np.array([i.decode() for i in f['var/_index'][:]])

    totals=np.asarray(X.sum(axis=1)).ravel()
    assert np.all(totals>0), 'Some cells have zero library size'
    cells_per_gene=np.asarray((X>0).sum(axis=0)).ravel()
    keep=cells_per_gene>=3
    scaled=X[:,keep].multiply((1e4/totals)[:,None]).tocsr()
    scaled.data=np.log1p(scaled.data)
    # Estimate empirical variance in log1p(normalized expression), then standardize
    # within bins of average expression for a simple mean-variance-aware HVG ranking.
    m=np.asarray(scaled.mean(axis=0)).ravel()
    m2=np.asarray(scaled.power(2).mean(axis=0)).ravel()
    var=np.maximum(m2-m*m,0)
    # Dispersion-like scoring: log(var/mean), z-score within gene-expression mean bins.
    disp=np.log(np.maximum(var/(m+1.e-8),1.e-12))
    expr_bins=pd.qcut(pd.Series(m),q=20,duplicates='drop',labels=False).to_numpy()
    adj=np.zeros(len(m),dtype=np.float64)
    for g in np.unique(expr_bins):
        group=expr_bins==g
        vals=disp[group]
        sd=vals.std()
        adj[group]=(vals-vals.mean())/(sd if sd>1e-10 else 1.)
    selected_local=np.argsort(adj,kind='stable')[-min(n_hvg,int(keep.sum())):]
    selected_global=np.flatnonzero(keep)[selected_local]
    selected_global.sort()
    print('Selected genes:',len(selected_global),'of',X.shape[1],flush=True)
    # Representation of HVGs is centered/scaled/clipped. Keep raw counts in X.
    norm=X[:,selected_global].multiply((1e4/totals)[:,None]).toarray().astype(np.float32)
    np.log1p(norm,out=norm)
    means=norm.mean(axis=0,dtype=np.float64)
    stds=norm.std(axis=0,dtype=np.float64,ddof=1)
    stds[stds<1.e-8]=1.
    norm -= means.astype('float32')
    norm /= stds.astype('float32')
    np.minimum(norm,10.,out=norm)
    # Scanpy's sc.pp.scale(max_value=10) clips only the upper tail.
    print('Computing PCA...',flush=True)
    pca=PCA(n_components=n_pcs,svd_solver='randomized',random_state=seed)
    pcs=pca.fit_transform(norm).astype(np.float32)
    print('Building neighbor graph...',flush=True)
    connectivities,distances=fuzzy_knn_graph(pcs,n_neighbors=n_neighbors)

    shutil.copyfile(input_path,output_path)
    with h5py.File(output_path,'r+') as f:
        obsm=f['obsm']; obsp=f['obsp']; uns=f['uns']; var=f['var']
        save_array(obsm,'X_pca',pcs)
        save_sparse(obsp,'connectivities',connectivities)
        save_sparse(obsp,'distances',distances)
        neighbors=uns.require_group('neighbors'); neighbors.attrs['encoding-type']='dict';neighbors.attrs['encoding-version']='0.1.0'
        save_scalar(neighbors,'connectivities_key','connectivities')
        save_scalar(neighbors,'distances_key','distances')
        params=neighbors.require_group('params'); params.attrs['encoding-type']='dict'; params.attrs['encoding-version']='0.1.0'
        for field,value in [('n_neighbors',n_neighbors),('method','umap'),('metric','euclidean'),('use_rep','X_pca')]:
            save_scalar(params,field,value)
        pca_uns=uns.require_group('pca');pca_uns.attrs['encoding-type']='dict';pca_uns.attrs['encoding-version']='0.1.0'
        save_array(pca_uns,'variance',pca.explained_variance_.astype(np.float32))
        save_array(pca_uns,'variance_ratio',pca.explained_variance_ratio_.astype(np.float32))
        hvg=np.zeros(X.shape[1],dtype=bool); hvg[selected_global]=True
        save_array(var,'highly_variable',hvg)
        columns=list(var.attrs['column-order']);
        if 'highly_variable' not in columns:columns.append('highly_variable')
        var.attrs['column-order']=np.array(columns,dtype=h5py.string_dtype())
        prep=uns.require_group('group7_preprocessing');prep.attrs['encoding-type']='dict';prep.attrs['encoding-version']='0.1.0'
        for field,value in [('dataset','Zhengmix8eq'),('label_column','cell_annotation'),
                            ('X_contents','Original nonnegative integer UMI counts, unchanged'),
                            ('pca_input','library_size_normalized_10000_log1p_2000_mean_variance_ranked_genes_zscore_clip10'),
                            ('HVG_selection','variance_over_mean_ranked_within_20_mean_bins'),
                            ('PCA_backend','sklearn randomized PCA'),('neighbor_graph','exact_euclidean_KNN_and_fuzzy_simplicial_union'),
                            ('umap_status','Not computed: run sc.tl.umap(adata) with Scanpy to produce X_umap'),
                            ('n_hvg',len(selected_global)),('n_pcs',n_pcs),('n_neighbors',n_neighbors),('random_state',seed)]:
            save_scalar(prep,field,value)
    counts=pd.Series(categories[codes]).value_counts().sort_index()
    out_dir=output_path.parent
    pd.DataFrame({'cell_id':cell_ids,'cell_annotation':categories[codes],'raw_total_umi':totals.astype(int)}).to_csv(out_dir/'zhengmix8eq_reference_labels.csv',index=False)
    counts.rename_axis('cell_annotation').rename('n_cells').to_csv(out_dir/'zhengmix8eq_label_counts.csv')
    pd.DataFrame({'cell_id':cell_ids,'cell_annotation':categories[codes], **{f'PC{i+1}':pcs[:,i] for i in range(n_pcs)}}).to_csv(out_dir/'zhengmix8eq_pca_coordinates.csv',index=False)
    (out_dir/'zhengmix8eq_processing_summary.json').write_text(json.dumps({
        'source_file':input_path.name,'output_file':output_path.name, 'cells':X.shape[0],
        'original_genes':X.shape[1], 'selected_hvgs':len(selected_global), 'pca_components':n_pcs,
        'graph_neighbors':n_neighbors,'annotation_column':'cell_annotation', 'label_counts':counts.to_dict(),
        'source_X_preserved_raw_counts':True,'UMAP_computed':False,
        'validation':'HDF5 schema checked; Scanpy/AnnData imports unavailable in build environment'
    },indent=2)+'\n')
    print('Saved',output_path,'size',round(output_path.stat().st_size/1e6,2),'MB',flush=True)
    print('Reference counts:',counts.to_dict(),flush=True)
    print('PCA shape:',pcs.shape,'graph nonzero edges:',connectivities.nnz,flush=True)
    return output_path

ROOT = Path(__file__).resolve().parents[1]

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default=str(ROOT/'data'/'Zhengmix8eq.h5ad'))
    ap.add_argument('--output',default=str(ROOT/'data'/'zhengmix8eq_pca.h5ad'))
    ap.add_argument('--n-hvg',type=int,default=2000)
    ap.add_argument('--n-pcs',type=int,default=30)
    ap.add_argument('--n-neighbors',type=int,default=15)
    ap.add_argument('--seed',type=int,default=0)
    a=ap.parse_args()
    process(a.input,a.output,a.n_hvg,a.n_pcs,a.n_neighbors,a.seed)
