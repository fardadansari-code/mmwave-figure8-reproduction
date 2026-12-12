"""Training/validation-only input diagnostics; no neural optimizer or test metrics."""
import argparse
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial import cKDTree


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',required=True)
    parser.add_argument('--validation-limit',type=int,default=16384)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('bn_audit',root/'diagnostics/batchnorm_audit.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    data=Path(args.data_dir)
    if not helper._selected_cache_matches(data,helper.V1_SELECTED_FILES):
        raise ValueError('Input bytes differ from frozen V1')
    inputs=np.load(data/'inputs.npy',mmap_mode='r',allow_pickle=False)
    labels=np.load(data/'labels.npy',mmap_mode='r',allow_pickle=False)
    with np.load(data/'split_indices.npz',allow_pickle=False) as saved:
        train=saved['train'].copy();validation=saved['validation'].copy()
        test=saved['test'].copy()  # Index disjointness only; no test examples/labels accessed.
        raw_ids=saved['valid_raw_ids'].copy()
    joined=np.concatenate([train,validation,test])
    assert len(np.unique(joined))==len(inputs)==len(joined)
    assert np.array_equal(np.sort(joined),np.arange(len(inputs)))
    limit=len(validation) if args.validation_limit==0 else args.validation_limit
    if limit<1:raise ValueError('validation-limit must be positive or zero for all')
    validation=validation[:limit]
    x=np.ascontiguousarray(inputs[train].reshape(len(train),16))
    y=np.asarray(labels[train])
    vx=np.ascontiguousarray(inputs[validation].reshape(len(validation),16))
    vy=np.asarray(labels[validation])
    assert np.isfinite(x).all() and np.isfinite(vx).all()
    assert np.all(x>=0) and np.all(vx>=0)
    assert np.all(x.max(axis=1)==1) and np.all(vx.max(axis=1)==1)
    training_counts=np.bincount(y,minlength=64)
    encoded=x.view(np.dtype((np.void,x.dtype.itemsize*x.shape[1]))).ravel()
    unique,inverse,counts=np.unique(encoded,return_inverse=True,return_counts=True)
    pairs,pair_counts=np.unique(inverse.astype(np.int64)*64+y,return_counts=True)
    maximum_label_count=np.zeros(len(unique),dtype=np.int64)
    np.maximum.at(maximum_label_count,pairs//64,pair_counts)
    label_diversity=np.bincount(pairs//64,minlength=len(unique))
    started=time.perf_counter()
    tree=cKDTree(x.astype(np.float64),leafsize=32)
    build_seconds=time.perf_counter()-started
    started=time.perf_counter()
    distance,neighbor=tree.query(vx.astype(np.float64),k=1,eps=0,p=2,workers=2)
    query_seconds=time.perf_counter()-started
    prediction=y[neighbor]
    result={
        'record_type':'INPUT_INFORMATION_DIAGNOSTIC_NOT_A_PAPER_MODEL_COMPARISON',
        'dataset_id':helper.V1_DATASET_ID,'source_files':helper.V1_SELECTED_FILES,
        'numpy':np.__version__,'scipy':scipy.__version__,
        'train_samples':len(train),'validation_diagnostic_samples':len(validation),
        'validation_selection':'First fixed indices in saved validation partition; not chosen for score',
        'input_shape':list(inputs.shape),'label_range_train':[int(y.min()),int(y.max())],
        'training_label_counts':training_counts.tolist(),
        'training_majority_class_validation_accuracy':float(np.mean(vy==int(training_counts.argmax()))),
        'pooled_argmax_matches_target_four_beam_group_train':float(np.mean(x.argmax(axis=1)==y//4)),
        'pooled_argmax_matches_target_four_beam_group_validation':float(np.mean(vx.argmax(axis=1)==vy//4)),
        'unique_exact_training_feature_vectors':len(unique),
        'repeated_training_feature_rows':int(len(train)-len(unique)),
        'training_feature_groups_with_conflicting_labels':int(np.sum(label_diversity>1)),
        'unavoidable_exact_collision_training_errors':int(len(train)-maximum_label_count.sum()),
        'nearest_neighbor_validation_accuracy':float(np.mean(prediction==vy)),
        'nearest_neighbor_mean_absolute_index_error':float(np.abs(prediction-vy).mean()),
        'nearest_neighbor_same_four_beam_group_fraction':float(np.mean(prediction//4==vy//4)),
        'zero_distance_validation_neighbors':int(np.sum(distance==0)),
        'tree_build_seconds':build_seconds,'query_seconds':query_seconds,
        'test_examples_or_metrics_accessed':False,'neural_training':False,
        'limits':['1-NN is a diagnostic using the entire saved training partition, not a fair fourth architecture.',
                  'A high score shows useful information exists; a low score does not prove a Bayes ceiling.',
                  'Exact float32 collisions are inspected only on the training partition.',
                  'No scientific preprocessing, model or benchmark result is changed.']}
    out=root/'diagnostics/reports/v2_input_information_audit.json'
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['train_samples','validation_diagnostic_samples',
        'training_majority_class_validation_accuracy','pooled_argmax_matches_target_four_beam_group_validation',
        'unavoidable_exact_collision_training_errors','nearest_neighbor_validation_accuracy',
        'nearest_neighbor_mean_absolute_index_error','tree_build_seconds','query_seconds']},indent=2),flush=True)


if __name__=='__main__':main()
