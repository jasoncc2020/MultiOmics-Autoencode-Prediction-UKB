"""
data_notorch_lite.py

Multi-modal feature data loader for .mat files.
Supports merged-by-visit or per-modality loading.
"""

import numpy as np
from scipy.io import loadmat
from typing import Optional, List, Union, Dict, Any


def _as_list(x: Any) -> Optional[List]:
    """Convert input to list if not None."""
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _extract_visit_from_key(key: str) -> str:
    """Extract visit identifier from modality key (e.g., 'S3_V3' -> 'V3')."""
    parts = key.split("_")
    if len(parts) != 2 or not parts[1].startswith("V"):
        raise ValueError(
            f"Invalid modality key format: '{key}' "
            f"(expected format: 'S<num>_V<num>', e.g., 'S3_V3')"
        )
    return parts[1]


def _to_str_list(x: Any) -> List[str]:
    """Convert various input types to string list."""
    if x is None:
        return []
    
    if isinstance(x, str):
        return [x]
    
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            if item is None:
                continue
            if isinstance(item, str):
                out.append(item)
                continue
            
            arr = np.asarray(item)
            if arr.ndim == 0:
                out.append(str(arr.item()))
            else:
                out.extend(str(s) for s in arr.reshape(-1).tolist())
        return out
    
    arr = np.asarray(x)
    if arr.ndim == 0:
        return [str(arr.item())]
    return [str(s) for s in arr.reshape(-1).tolist()]


def load_feature_data(
    inputfile: str,
    select: Optional[Union[str, List[str]]] = None,
    merge_by_visit: bool = True,
    merged_key_prefix: str = "MERGED_",
    block_sep: str = "__",
    block_order: str = "sorted",
    quiet: bool = False,
) -> tuple:
    """
    Load multi-modal feature data from .mat file.
    
    Args:
        inputfile: Path to .mat file
        select: Modality keys to load (None = load all)
        merge_by_visit: If True, merge modalities by visit; else keep separate
        merged_key_prefix: Prefix for merged visit keys (e.g., "MERGED_V3")
        block_sep: Separator between modality and block name
        block_order: Block ordering ("sorted" or "as_is")
        quiet: If True, suppress progress messages
    
    Returns:
        (featdata_alltypes, meta): Feature data dict and metadata
        
    Structure (merged_by_visit=True):
        featdata_alltypes = {
            "MERGED_V3__area": {
                "data": np.ndarray,
                "subjects": np.ndarray,
                "feature_names": list,
                "group": ["S2", "S3"],  # source groups
                "group_per_subject": np.ndarray,
                "visit": "V3",
                "block": "area",
                ...
            }
        }
    """
    # Load .mat file
    C = loadmat(inputfile, simplify_cells=True)
    all_top_keys = [k for k in C.keys() if not k.startswith("__")]
    
    if len(all_top_keys) == 0:
        raise RuntimeError(f"No valid modalities found in {inputfile}")
    
    # Select modalities
    select_list = _as_list(select)
    if select_list is None:
        top_keys = all_top_keys
    else:
        missing = [k for k in select_list if k not in C]
        if missing:
            available = sorted(all_top_keys)[:30]
            raise KeyError(
                f"Selected keys not found: {missing}\n"
                f"Available keys (first 30): {available}"
            )
        top_keys = select_list
    
    # Parse each top-level modality into blocks
    per_top = {}
    for topk in top_keys:
        v = C[topk]
        
        # Validate structure
        if not isinstance(v, dict):
            raise ValueError(
                f"Top-level entry '{topk}' must be a struct/dict, "
                f"got type={type(v).__name__}"
            )
        
        if "eid" not in v or "blocks" not in v:
            raise ValueError(
                f"Modality '{topk}' missing required fields: 'eid' and 'blocks'"
            )
        
        eid = np.asarray(v["eid"]).reshape(-1)
        blocks = v["blocks"]
        
        if not isinstance(blocks, dict) or len(blocks) == 0:
            raise ValueError(f"'{topk}.blocks' is empty or not a dict")
        
        # Extract visit and group
        visit = v.get("visit", _extract_visit_from_key(topk))
        group = v.get("subtype", topk.split("_")[0])
        
        # Order block keys
        blk_keys = list(blocks.keys())
        if block_order == "sorted":
            blk_keys = sorted(blk_keys)
        elif block_order != "as_is":
            raise ValueError("block_order must be 'sorted' or 'as_is'")
        
        # Process each block
        blocks_out = {}
        for blk_name in blk_keys:
            blk = blocks[blk_name]
            
            if not isinstance(blk, dict) or "X" not in blk:
                raise ValueError(
                    f"'{topk}.blocks.{blk_name}' missing dict or 'X' field"
                )
            
            X = np.asarray(blk["X"])
            
            # Validate dimensions
            if X.ndim != 2:
                raise ValueError(
                    f"'{topk}.blocks.{blk_name}.X' must be 2D, "
                    f"got shape={X.shape}"
                )
            
            if X.shape[0] != eid.shape[0]:
                raise ValueError(
                    f"'{topk}.blocks.{blk_name}': X rows != eid length "
                    f"({X.shape[0]} vs {eid.shape[0]})"
                )
            
            # Process feature names
            fns = _to_str_list(blk.get("feature_names", None))
            if len(fns) == 0:
                fns = [f"{blk_name}_{i}" for i in range(X.shape[1])]
            
            if len(fns) != X.shape[1]:
                raise ValueError(
                    f"'{topk}.blocks.{blk_name}': feature_names length mismatch "
                    f"({len(fns)} vs {X.shape[1]})"
                )
            
            blocks_out[blk_name] = {
                "X": X.astype(np.float32, copy=False),
                "feature_names": fns,
                "source_var": blk.get("source_var", None),
            }
        
        per_top[topk] = {
            "eid": eid,
            "visit": str(visit),
            "group": str(group),
            "blocks": blocks_out,
        }
        
        if not quiet:
            print(
                f"[load] {topk:15s}  group={group:4s}  visit={visit:4s}  "
                f"blocks={list(blocks_out.keys())}"
            )
    
    # =================================================================
    # Mode 1: No merge - output as modality__block
    # =================================================================
    if not merge_by_visit:
        featdata_alltypes = {}
        
        for topk, item in per_top.items():
            eid = item["eid"]
            for blk_name, blk in item["blocks"].items():
                mod_name = f"{topk}{block_sep}{blk_name}"
                
                featdata_alltypes[mod_name] = {
                    "data": blk["X"],
                    "subjects": eid.copy(),
                    "feature_names": blk["feature_names"],
                    "group": item["group"],
                    "visit": item["visit"],
                    "block": blk_name,
                    "source_var": blk.get("source_var", None),
                    "source_modalities": [topk],
                    "source_per_subject": np.asarray([topk] * eid.shape[0]),
                    "group_per_subject": np.asarray([item["group"]] * eid.shape[0]),
                }
        
        meta = {
            "inputfile": inputfile,
            "selected": top_keys,
            "merged_by_visit": False,
            "modalities": list(featdata_alltypes.keys()),
        }
        
        return featdata_alltypes, meta
    
    # =================================================================
    # Mode 2: Merge by visit - vertically stack subjects
    # =================================================================
    by_visit = {}
    for topk, item in per_top.items():
        by_visit.setdefault(item["visit"], []).append((topk, item))
    
    featdata_alltypes = {}
    
    for vv, items in by_visit.items():
        base_topk, base_item = items[0]
        base_block_names = list(base_item["blocks"].keys())
        
        # Validate all modalities in this visit have same blocks
        for topk, it in items[1:]:
            if list(it["blocks"].keys()) != base_block_names:
                raise ValueError(
                    f"Visit {vv}: block mismatch between '{topk}' and '{base_topk}'"
                )
        
        merged_visit_key = f"{merged_key_prefix}{vv}"
        source_groups = sorted({topk.split("_")[0] for topk, _ in items})
        
        # Process each block
        for blk_name in base_block_names:
            base_blk = base_item["blocks"][blk_name]
            base_D = base_blk["X"].shape[1]
            base_fns = base_blk["feature_names"]
            
            X_list = []
            eid_list = []
            src_top_list = []
            
            for topk, it in items:
                blk = it["blocks"][blk_name]
                
                # Validate dimensions and feature names
                if blk["X"].shape[1] != base_D:
                    raise ValueError(
                        f"Visit {vv} block {blk_name}: dimension mismatch - "
                        f"'{topk}' has {blk['X'].shape[1]} vs base {base_D}"
                    )
                
                if blk["feature_names"] != base_fns:
                    raise ValueError(
                        f"Visit {vv} block {blk_name}: feature_names mismatch "
                        f"between '{topk}' and '{base_topk}'"
                    )
                
                X_list.append(blk["X"])
                eid_i = np.asarray(it["eid"]).reshape(-1)
                eid_list.append(eid_i)
                src_top_list.extend([topk] * eid_i.shape[0])
            
            # Merge data
            X_merged = np.concatenate(X_list, axis=0).astype(np.float32, copy=False)
            eid_merged = np.concatenate(eid_list, axis=0)
            
            src_per_subject = np.asarray(src_top_list)
            grp_per_subject = np.asarray(
                [s.split("_")[0] for s in src_per_subject.tolist()]
            )
            
            mod_name = f"{merged_visit_key}{block_sep}{blk_name}"
            
            featdata_alltypes[mod_name] = {
                "data": X_merged,
                "subjects": eid_merged,
                "feature_names": base_fns,
                "group": source_groups,
                "group_per_subject": grp_per_subject,
                "visit": vv,
                "block": blk_name,
                "source_modalities": [topk for topk, _ in items],
                "source_per_subject": src_per_subject,
            }
            
            if not quiet:
                print(
                    f"[merge] {mod_name:30s}  shape={X_merged.shape}  "
                    f"groups={source_groups}"
                )
    
    meta = {
        "inputfile": inputfile,
        "selected": top_keys,
        "merged_by_visit": True,
        "merged_modalities": list(featdata_alltypes.keys()),
        "visits": sorted(by_visit.keys()),
    }
    
    return featdata_alltypes, meta