"""
FaceAttend V2 — Pretrained Model Downloader & Zero-DCE++ ONNX Exporter
=======================================================================
Downloads official pretrained weights for the FaceAttend V2 CV pipeline:
  1. EdgeFace-XS (edgeface_xs_gamma_06.onnx)  — ~7.3 MB
  2. GhostFaceNet (ghostface_fp32.onnx)       — ~16.2 MB
  3. MobileNetV3 Anti-Spoofing (anti-spoof-mn3.onnx) — ~12.3 MB
  4. Zero-DCE++ (Epoch99.pth -> zero_dce_pp.onnx)    — ~52 KB

Note: Buffalo_S (SCRFD detector + ArcFace baseline) is managed automatically
by InsightFace (~/.insightface/models/buffalo_s).
"""

from __future__ import annotations

import io
import pickle
import struct
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import requests

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

MODEL_REGISTRY = {
    "edgeface_xs": {
        "filename": "edgeface_xs_gamma_06.onnx",
        "url": "https://huggingface.co/yakhyo/uniface-weights/resolve/main/edgeface_xs_gamma_06.onnx",
        "description": "EdgeFace-XS (gamma=0.6, 1.77M params, 112x112 -> 512-d)",
    },
    "ghostfacenet_v2": {
        "filename": "ghostface_fp32.onnx",
        "url": "https://media.githubusercontent.com/media/andestech/ModelZoo/master/GhostFaceNet/Model/ghostface_fp32.onnx",
        "description": "GhostFaceNet FP32 ONNX (112x112 -> 512-d)",
    },
    "anti_spoof_mn3": {
        "filename": "anti-spoof-mn3.onnx",
        "url": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/anti-spoof-mn3/anti-spoof-mn3.onnx",
        "description": "MobileNetV3 Passive Face Anti-Spoofing (tight 128x128 face crop)",
    },
    "minifasnet_v2": {
        "filename": "minifasnet_v2.onnx",
        "url": "https://huggingface.co/yakhyo/uniface-weights/resolve/main/minifasnet_v2.onnx",
        "description": "MiniFASNetV2 Passive Face Anti-Spoofing (2.7x context 80x80 crop)",
    },
    "zero_dce_pp_pth": {
        "filename": "Epoch99.pth",
        "url": "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/main/Zero-DCE%2B%2B/snapshots_Zero_DCE%2B%2B/Epoch99.pth",
        "description": "Zero-DCE++ official PyTorch checkpoint (~10K params)",
    },
}


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000 and not force:
        print(f"  [skip] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return dest

    print(f"  [download] {dest.name} from {url} ...")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 128):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    print(f"  [ok] {dest.name} ({dest.stat().st_size:,} bytes)")
    return dest


# ── Pure-Python PyTorch .pth (legacy & zip) reader for Zero-DCE++ ─────────

def _read_pytorch_state_dict_numpy(pth_path: Path) -> Dict[str, np.ndarray]:
    """Read a PyTorch state_dict (.pth) into {name: np.ndarray} without needing torch."""
    raw = pth_path.read_bytes()

    # Case 1: Modern PyTorch ZIP archive format
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            names = zf.namelist()
            pkl_name = next(n for n in names if n.endswith("data.pkl"))
            prefix = pkl_name.rsplit("data.pkl", 1)[0]
            storage_cache: Dict[str, np.ndarray] = {}

            def persistent_load(saved_id):
                # ('storage', storage_type, key, location, size)
                _, storage_type, key, _loc, size = saved_id
                dtype_map = {
                    "FloatStorage": np.float32,
                    "DoubleStorage": np.float64,
                    "HalfStorage": np.float16,
                    "LongStorage": np.int64,
                    "IntStorage": np.int32,
                    "ByteStorage": np.uint8,
                }
                dt = dtype_map.get(getattr(storage_type, "__name__", str(storage_type)), np.float32)
                if key not in storage_cache:
                    data_bytes = zf.read(f"{prefix}data/{key}")
                    storage_cache[key] = np.frombuffer(data_bytes, dtype=dt)
                return storage_cache[key]

            return _unpickle_torch(zf.read(pkl_name), persistent_load)

    # Case 2: Legacy PyTorch tar/multi-pickle format (like Epoch99.pth from 2021!)
    buf = io.BytesIO(raw)
    _magic = pickle.load(buf)
    _protocol = pickle.load(buf)
    _sys_info = pickle.load(buf)

    # Read pickled state_dict metadata with persistent_load stubs
    storage_specs: Dict[str, Tuple[np.dtype, int]] = {}
    storage_arrays: Dict[str, np.ndarray] = {}

    class _StorageRef:
        def __init__(self, key: str, dtype: np.dtype, size: int):
            self.key = key
            self.dtype = dtype
            self.size = size

    def persistent_load_legacy(saved_id):
        # ('storage', storage_type, root_key, location, size, view_metadata)
        storage_type = saved_id[1]
        key = str(saved_id[2])
        size = int(saved_id[4])
        dtype_map = {
            "FloatStorage": np.float32,
            "DoubleStorage": np.float64,
            "HalfStorage": np.float16,
            "LongStorage": np.int64,
            "IntStorage": np.int32,
            "ByteStorage": np.uint8,
        }
        dt = dtype_map.get(getattr(storage_type, "__name__", str(storage_type)), np.float32)
        storage_specs[key] = (dt, size)
        return _StorageRef(key, dt, size)

    # Unpickle body while tracking tensor rebuild specs
    pending_tensors = []

    class _PendingTensor:
        def __init__(self, ref, offset, shape, stride):
            self.ref = ref
            self.offset = offset
            self.shape = shape
            self.stride = stride

    state = _unpickle_torch_legacy(buf, persistent_load_legacy, _PendingTensor, pending_tensors)
    deserialized_keys = pickle.load(buf)
    for key in deserialized_keys:
        key_str = str(key)
        # Each storage in legacy format is preceded by uint64 element count
        count = struct.unpack("<Q", buf.read(8))[0]
        dt, _sz = storage_specs[key_str]
        nbytes = count * np.dtype(dt).itemsize
        storage_arrays[key_str] = np.frombuffer(buf.read(nbytes), dtype=dt).copy()

    # Materialize arrays
    result: Dict[str, np.ndarray] = {}
    for k, v in state.items():
        if isinstance(v, _PendingTensor):
            arr = storage_arrays[v.ref.key]
            nelem = int(np.prod(v.shape)) if len(v.shape) > 0 else 1
            sub = arr[v.offset : v.offset + nelem].reshape(v.shape)
            result[k] = sub
    return result


class _DummyStorageType:
    pass


def _make_storage_class(name: str):
    return type(name, (_DummyStorageType,), {})


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks):
    nelem = int(np.prod(size)) if len(size) > 0 else 1
    return storage[storage_offset : storage_offset + nelem].reshape(size).copy()


def _unpickle_torch(data: bytes, persistent_load):
    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild_tensor_v2
            if module == "torch" and "Storage" in name:
                return _make_storage_class(name)
            if module == "collections" and name == "OrderedDict":
                from collections import OrderedDict
                return OrderedDict
            return super().find_class(module, name)

    u = _Unpickler(io.BytesIO(data))
    u.persistent_load = persistent_load
    return u.load()


def _unpickle_torch_legacy(buf: io.BytesIO, persistent_load, pending_cls, pending_list):
    def _rebuild_legacy(storage, storage_offset, size, stride, *args, **kwargs):
        t = pending_cls(storage, storage_offset, size, stride)
        pending_list.append(t)
        return t

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild_legacy
            if module == "torch" and "Storage" in name:
                return _make_storage_class(name)
            if module == "collections" and name == "OrderedDict":
                from collections import OrderedDict
                return OrderedDict
            return super().find_class(module, name)

    u = _Unpickler(buf)
    u.persistent_load = persistent_load
    return u.load()


def export_zero_dce_pp_to_onnx(pth_path: Path, onnx_path: Path) -> Path:
    """
    Build an exact ONNX graph for Zero-DCE++ (enhance_net_nopool, Li et al. TPAMI 2022)
    from official Epoch99.pth weights (~10K parameters).

    Architecture (scale_factor=1 on input tensor [1, 3, H, W] in [0, 1]):
      e_conv1..7: Depthwise-separable Conv (3x3 depthwise + 1x1 pointwise)
      x1 = ReLU(e_conv1(x))
      x2 = ReLU(e_conv2(x1))
      x3 = ReLU(e_conv3(x2))
      x4 = ReLU(e_conv4(x3))
      x5 = ReLU(e_conv5(concat(x3, x4)))
      x6 = ReLU(e_conv6(concat(x2, x5)))
      x_r = Tanh(e_conv7(concat(x1, x6)))   # 3-channel curve map shared across 8 iterations
      for _ in range(8):
          x = x + x_r * (x * x - x)
    """
    sd = _read_pytorch_state_dict_numpy(pth_path)
    if not sd:
        raise RuntimeError(f"Failed to read weights from {pth_path}")

    # Strip optional DataParallel 'module.' prefix
    weights = {k.replace("module.", ""): v.astype(np.float32) for k, v in sd.items()}

    initializers = []
    nodes = []

    def add_init(name: str, arr: np.ndarray):
        initializers.append(numpy_helper.from_array(arr.astype(np.float32), name=name))

    def add_dsconv(prefix: str, inp: str, out: str, activation: str = "Relu"):
        dw_w = weights[f"{prefix}.depth_conv.weight"]
        dw_b = weights[f"{prefix}.depth_conv.bias"]
        pw_w = weights[f"{prefix}.point_conv.weight"]
        pw_b = weights[f"{prefix}.point_conv.bias"]
        groups = int(dw_w.shape[0])

        add_init(f"{prefix}_dw_w", dw_w)
        add_init(f"{prefix}_dw_b", dw_b)
        add_init(f"{prefix}_pw_w", pw_w)
        add_init(f"{prefix}_pw_b", pw_b)

        dw_out = f"{prefix}_dw"
        pw_out = f"{prefix}_pw"
        nodes.append(
            helper.make_node(
                "Conv",
                inputs=[inp, f"{prefix}_dw_w", f"{prefix}_dw_b"],
                outputs=[dw_out],
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
                strides=[1, 1],
                group=groups,
            )
        )
        nodes.append(
            helper.make_node(
                "Conv",
                inputs=[dw_out, f"{prefix}_pw_w", f"{prefix}_pw_b"],
                outputs=[pw_out],
                kernel_shape=[1, 1],
                pads=[0, 0, 0, 0],
                strides=[1, 1],
                group=1,
            )
        )
        nodes.append(helper.make_node(activation, inputs=[pw_out], outputs=[out]))

    add_dsconv("e_conv1", "input", "x1", "Relu")
    add_dsconv("e_conv2", "x1", "x2", "Relu")
    add_dsconv("e_conv3", "x2", "x3", "Relu")
    add_dsconv("e_conv4", "x3", "x4", "Relu")

    nodes.append(helper.make_node("Concat", inputs=["x3", "x4"], outputs=["cat34"], axis=1))
    add_dsconv("e_conv5", "cat34", "x5", "Relu")

    nodes.append(helper.make_node("Concat", inputs=["x2", "x5"], outputs=["cat25"], axis=1))
    add_dsconv("e_conv6", "cat25", "x6", "Relu")

    nodes.append(helper.make_node("Concat", inputs=["x1", "x6"], outputs=["cat16"], axis=1))
    add_dsconv("e_conv7", "cat16", "x_r", "Tanh")

    # 8-iteration curve enhancement: x = x + x_r * (x^2 - x)
    cur = "input"
    for i in range(8):
        sq = f"sq_{i}"
        diff = f"diff_{i}"
        prod = f"prod_{i}"
        nxt = "enhanced" if i == 7 else f"iter_{i}"
        nodes.append(helper.make_node("Mul", inputs=[cur, cur], outputs=[sq]))
        nodes.append(helper.make_node("Sub", inputs=[sq, cur], outputs=[diff]))
        nodes.append(helper.make_node("Mul", inputs=["x_r", diff], outputs=[prod]))
        nodes.append(helper.make_node("Add", inputs=[cur, prod], outputs=[nxt]))
        cur = nxt

    inp_vi = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "H", "W"])
    out_vi = helper.make_tensor_value_info("enhanced", TensorProto.FLOAT, [1, 3, "H", "W"])

    graph = helper.make_graph(nodes, "ZeroDCEPlusPlus", [inp_vi], [out_vi], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(onnx_path))
    total_params = sum(int(v.size) for v in weights.values())
    print(f"  [ok] Exported {onnx_path.name} ({total_params:,} params, {onnx_path.stat().st_size:,} bytes)")
    return onnx_path


def download_all(weights_dir: Path = WEIGHTS_DIR, force: bool = False) -> Dict[str, Path]:
    weights_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    print(f"Downloading FaceAttend V2 pretrained models into {weights_dir} ...")
    for key, meta in MODEL_REGISTRY.items():
        dest = weights_dir / meta["filename"]
        paths[key] = download_file(meta["url"], dest, force=force)

    zero_dce_onnx = weights_dir / "zero_dce_pp.onnx"
    if not zero_dce_onnx.exists() or force:
        export_zero_dce_pp_to_onnx(paths["zero_dce_pp_pth"], zero_dce_onnx)
    else:
        print(f"  [skip] {zero_dce_onnx.name} already exists ({zero_dce_onnx.stat().st_size:,} bytes)")
    paths["zero_dce_pp"] = zero_dce_onnx
    return paths


if __name__ == "__main__":
    download_all()
