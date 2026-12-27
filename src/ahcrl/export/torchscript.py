"""Generic TorchScript and grouped-Q4 weight packing for LibTorch C++ submissions."""

# ruff: noqa: E501

from __future__ import annotations

import copy
import io
import struct
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn

ATCODER_SOURCE_LIMIT_BYTES = 512 * 1024
BASE91_ALPHABET = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~"'
)
Q4_MAGIC = b"AHCRLQ4\x01"
Q4_GROUP_SIZE = 128
Q4_MIN_VALUES = 2048


def base91_encode(data: bytes) -> str:
    """Encode arbitrary binary payload into ASCII Base91."""
    out: list[str] = []
    queue = 0
    bits = 0
    for byte in data:
        queue |= byte << bits
        bits += 8
        if bits > 13:
            value = queue & 8191
            if value > 88:
                queue >>= 13
                bits -= 13
            else:
                value = queue & 16383
                queue >>= 14
                bits -= 14
            out.extend((BASE91_ALPHABET[value % 91], BASE91_ALPHABET[value // 91]))
    if bits:
        out.append(BASE91_ALPHABET[queue % 91])
        if bits > 7 or queue > 90:
            out.append(BASE91_ALPHABET[queue // 91])
    return "".join(out)


def c_string_chunks(value: str, width: int = 120) -> str:
    """Format an ASCII string as concatenated C++ string literals."""
    chunks: list[str] = []
    for start in range(0, len(value), width):
        chunk = value[start : start + width]
        chunk = chunk.replace("\\", "\\\\").replace('"', '\\"').replace("?", "\\?")
        chunks.append(f'    "{chunk}"')
    return "\n".join(chunks)


def _validate_q4_group_size(group_size: int) -> None:
    if group_size <= 0 or group_size % 2 != 0 or group_size > 65534:
        raise ValueError(f"group_size must be an even integer in [2, 65534], got {group_size}")


def pack_q4_tensor(
    tensor: torch.Tensor,
    *,
    group_size: int = Q4_GROUP_SIZE,
    min_values: int = Q4_MIN_VALUES,
) -> bytes:
    """Pack a tensor into grouped signed-int4 (mode 0) or FP16 (mode 1 for small tensors)."""
    _validate_q4_group_size(group_size)
    values = tensor.detach().cpu().float().contiguous().reshape(-1)
    n = values.numel()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("cannot quantize non-finite weights")
    if n < min_values:
        half = values.to(torch.float16)
        if not bool(torch.isfinite(half).all()):
            raise ValueError("weights exceed FP16 range")
        return b"\x01" + half.numpy().astype("<f2").tobytes()
    codes = bytearray()
    scales = bytearray()
    for start in range(0, n, group_size):
        group = values[start : start + group_size]
        scale = float(group.abs().max()) / 7.0 or 1.0
        scales += struct.pack("<e", scale)
        quantized = torch.clamp(torch.round(group / scale), -8, 7).to(torch.int16) & 15
        if quantized.numel() % 2:
            quantized = torch.cat((quantized, torch.zeros(1, dtype=torch.int16)))
        packed = (quantized[::2] | (quantized[1::2] << 4)).to(torch.uint8)
        codes += packed.numpy().tobytes()
    return b"\x00" + struct.pack("<H", group_size) + bytes(codes) + bytes(scales)


def dequantize_q4_tensor(
    payload: bytes,
    shape: tuple[int, ...],
    *,
    group_size: int | None = None,
) -> torch.Tensor:
    """Inverse of :func:`pack_q4_tensor` for Python-side error checks and tests."""
    count = 1
    for dim in shape:
        count *= dim
    mode = payload[0]
    body = payload[1:]
    if mode == 1:
        values = np.frombuffer(body, dtype="<f2", count=count).astype(np.float32)
        return torch.from_numpy(values.copy()).reshape(shape)
    if mode != 0:
        raise ValueError(f"unsupported q4 tensor mode: {mode}")
    if len(body) < 2:
        raise ValueError("truncated q4 tensor header")
    stored_group_size = int(struct.unpack_from("<H", body, 0)[0])
    _validate_q4_group_size(stored_group_size)
    if group_size is not None and group_size != stored_group_size:
        raise ValueError(
            f"group_size mismatch: expected {group_size}, payload has {stored_group_size}"
        )
    body = body[2:]
    code_bytes = (count + 1) // 2
    num_scales = (count + stored_group_size - 1) // stored_group_size
    raw_codes = np.frombuffer(body[:code_bytes], dtype=np.uint8)
    scales = np.frombuffer(
        body[code_bytes : code_bytes + 2 * num_scales], dtype="<f2", count=num_scales
    ).astype(np.float32)
    lo = (raw_codes & 15).astype(np.int16)
    hi = ((raw_codes >> 4) & 15).astype(np.int16)
    unpacked = np.empty(code_bytes * 2, dtype=np.int16)
    unpacked[0::2] = lo
    unpacked[1::2] = hi
    unpacked = unpacked[:count]
    unpacked = np.where(unpacked >= 8, unpacked - 16, unpacked).astype(np.float32)
    scale_per_elem = np.repeat(scales, stored_group_size)[:count]
    return torch.from_numpy((unpacked * scale_per_elem).copy()).reshape(shape)


def quantize_policy_q4(
    policy: nn.Module,
    *,
    group_size: int = Q4_GROUP_SIZE,
    min_values: int = Q4_MIN_VALUES,
) -> nn.Module:
    """Return a CPU FP32 copy of ``policy`` with Q4/FP16 round-tripped parameters."""
    _validate_q4_group_size(group_size)
    quantized = copy.deepcopy(policy).to(device="cpu", dtype=torch.float32).eval()
    with torch.no_grad():
        for parameter in quantized.parameters():
            packed = pack_q4_tensor(parameter, group_size=group_size, min_values=min_values)
            parameter.copy_(dequantize_q4_tensor(packed, tuple(parameter.shape)))
    return quantized


def _trace_cpu_policy(
    policy: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
) -> Any:
    cpu_policy = copy.deepcopy(policy).to(device="cpu", dtype=torch.float32).eval()
    cpu_inputs = tuple(t.detach().to(device="cpu") for t in example_inputs)
    with torch.no_grad():
        return torch.jit.trace(cpu_policy, cpu_inputs, strict=False)


def export_torchscript(
    policy: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    *,
    preserved_attrs: Sequence[str] = (),
) -> bytes:
    """Trace and freeze a PyTorch policy module into FP32 TorchScript bytes."""
    traced = _trace_cpu_policy(policy, example_inputs)
    frozen = torch.jit.freeze(traced, preserved_attrs=list(preserved_attrs))
    buffer = io.BytesIO()
    torch.jit.save(frozen, buffer)
    return buffer.getvalue()


def export_q4_torchscript(
    policy: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    *,
    group_size: int = Q4_GROUP_SIZE,
    min_values: int = Q4_MIN_VALUES,
) -> bytes:
    """Save a weightless TorchScript graph skeleton + separately packed Q4/FP16 parameters.

    The C++ runtime restores all parameters via ``set_data`` and freezes the module
    at startup, so any PyTorch architecture exports with zero C++ model code.
    """
    _validate_q4_group_size(group_size)
    traced = _trace_cpu_policy(policy, example_inputs)
    parameters = list(traced.named_parameters())
    weights = bytearray(struct.pack("<I", len(parameters)))
    for name, parameter in parameters:
        encoded_name = name.encode("utf-8")
        weights += struct.pack("<H", len(encoded_name)) + encoded_name
        shape = tuple(parameter.shape)
        weights += struct.pack("<B", len(shape))
        for size in shape:
            weights += struct.pack("<I", size)
        weights += pack_q4_tensor(parameter, group_size=group_size, min_values=min_values)
        parameter.data = torch.empty(0, dtype=torch.float32)
    graph = io.BytesIO()
    torch.jit.save(traced, graph)
    skeleton = graph.getvalue()
    return Q4_MAGIC + struct.pack("<I", len(skeleton)) + skeleton + bytes(weights)


def find_latest_checkpoint(artifact_dir: Path, *, prefer_best: bool = True) -> Path:
    """Locate the latest run's best (or latest) checkpoint under ``artifact_dir``."""
    runs = [
        path
        for path in artifact_dir.glob("run_*")
        if (path / "checkpoint_latest.pt").exists() or (path / "checkpoint_best.pt").exists()
    ]
    if not runs:
        raise FileNotFoundError(f"no completed run found under {artifact_dir}")
    latest = max(runs, key=lambda path: path.stat().st_mtime)
    best = latest / "checkpoint_best.pt"
    if prefer_best and best.exists():
        return best
    return latest / "checkpoint_latest.pt"


def load_policy_from_checkpoint(
    checkpoint: Path,
    model_builder: Callable[[dict[str, Any]], nn.Module],
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint's policy network on CPU FP32 eval mode."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "config" not in payload or "model" not in payload:
        raise ValueError(f"checkpoint must contain 'config' and 'model': {checkpoint}")
    config = dict(payload["config"])
    model = model_builder(config).to(device="cpu", dtype=torch.float32)
    model.load_state_dict(payload["model"], strict=True)
    policy = cast(nn.Module, model.policy) if hasattr(model, "policy") else model
    return policy.eval(), config


CPP_RUNTIME_SNIPPET = r"""namespace ahcrl_rt {

struct Timer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    double elapsed_sec() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

inline std::vector<unsigned char> base91_decode(const std::string& encoded) {
    static const char* alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~\"";
    std::array<int, 256> table;
    table.fill(-1);
    for (int i = 0; i < 91; ++i) table[static_cast<unsigned char>(alphabet[i])] = i;
    std::vector<unsigned char> out;
    out.reserve(encoded.size() * 13 / 16 + 16);
    int value = -1, bits = 0;
    unsigned int queue = 0;
    for (unsigned char ch : encoded) {
        int x = table[ch];
        if (x < 0) continue;
        if (value < 0) {
            value = x;
        } else {
            value += x * 91;
            queue |= static_cast<unsigned int>(value) << bits;
            bits += (value & 8191) > 88 ? 13 : 14;
            while (bits >= 8) {
                out.push_back(static_cast<unsigned char>(queue & 255));
                queue >>= 8;
                bits -= 8;
            }
            value = -1;
        }
    }
    if (value >= 0) out.push_back(static_cast<unsigned char>((queue | (value << bits)) & 255));
    return out;
}

struct Q4Reader {
    const std::vector<unsigned char>& data;
    size_t pos = 0;

    unsigned char byte() { return data.at(pos++); }
    uint16_t u16() {
        uint16_t x = byte();
        return static_cast<uint16_t>(x | (static_cast<uint16_t>(byte()) << 8));
    }
    uint32_t u32() {
        uint32_t x = 0;
        for (int i = 0; i < 4; ++i) x |= static_cast<uint32_t>(byte()) << (8 * i);
        return x;
    }
    std::string text(size_t n) {
        if (pos > data.size() || n > data.size() - pos) throw std::runtime_error("truncated q4");
        std::string value(reinterpret_cast<const char*>(data.data() + pos), n);
        pos += n;
        return value;
    }
    float half() {
        uint16_t bits = u16();
        c10::Half h;
        std::memcpy(&h, &bits, sizeof(bits));
        return static_cast<float>(h);
    }
    torch::Tensor tensor() {
        int dims = byte();
        std::vector<int64_t> shape;
        shape.reserve(dims);
        int64_t count = 1;
        for (int i = 0; i < dims; ++i) {
            int64_t size = u32();
            shape.push_back(size);
            count *= size;
        }
        int mode = byte();
        std::vector<float> values(static_cast<size_t>(count));
        if (mode == 1) {
            for (float& v : values) v = half();
        } else if (mode == 0) {
            int64_t group_size = u16();
            if (group_size <= 0 || (group_size & 1) != 0) {
                throw std::runtime_error("bad q4 group_size");
            }
            size_t codes = pos;
            text(static_cast<size_t>((count + 1) / 2));
            std::vector<float> scales(static_cast<size_t>((count + group_size - 1) / group_size));
            for (float& s : scales) s = half();
            for (int64_t i = 0; i < count; ++i) {
                int code = (data.at(codes + static_cast<size_t>(i / 2)) >> (4 * (i & 1))) & 15;
                if (code >= 8) code -= 16;
                values[static_cast<size_t>(i)] = code * scales[static_cast<size_t>(i / group_size)];
            }
        } else {
            throw std::runtime_error("bad q4 tensor mode");
        }
        return torch::from_blob(values.data(), shape, torch::kFloat32).clone();
    }
};

inline torch::jit::Module load_model(
    const std::string& b91_data,
    const std::vector<std::string>& preserved_attrs = {}
) {
    auto bytes = base91_decode(b91_data);
    const std::string magic("AHCRLQ4\x01", 8);
    if (bytes.size() >= 8 && std::memcmp(bytes.data(), magic.data(), 8) == 0) {
        Q4Reader reader{bytes, 8};
        uint32_t graph_size = reader.u32();
        std::istringstream stream(reader.text(graph_size));
        auto module = torch::jit::load(stream, torch::kCPU);
        std::unordered_map<std::string, torch::Tensor> params;
        for (const auto& item : module.named_parameters(true)) params.emplace(item.name, item.value);
        uint32_t count = reader.u32();
        if (count != params.size()) throw std::runtime_error("q4 parameter count mismatch");
        torch::NoGradGuard guard;
        for (uint32_t i = 0; i < count; ++i) {
            auto name = reader.text(reader.u16());
            auto it = params.find(name);
            if (it == params.end()) throw std::runtime_error("unknown q4 parameter: " + name);
            it->second.set_data(reader.tensor());
            params.erase(it);
        }
        if (reader.pos != bytes.size()) throw std::runtime_error("q4 trailing bytes");
        module.eval();
        return torch::jit::freeze_module(module, preserved_attrs);
    }
    std::string raw(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::istringstream stream(raw);
    auto module = torch::jit::load(stream, torch::kCPU);
    module.eval();
    return module;
}

template <class T>
inline torch::Tensor as_tensor(
    std::vector<T>& data, std::initializer_list<int64_t> shape, torch::ScalarType dtype
) {
    return torch::from_blob(data.data(), shape, torch::TensorOptions().dtype(dtype));
}

inline int select_action(
    const torch::Tensor& logits,
    const uint8_t* mask,
    int count,
    double temperature,
    std::mt19937& rng
) {
    auto cpu = logits.to(torch::kCPU).to(torch::kFloat32).contiguous();
    const float* x = cpu.data_ptr<float>();
    int best = -1;
    for (int i = 0; i < count; ++i) {
        if ((mask == nullptr || mask[i]) && (best < 0 || x[i] > x[best])) best = i;
    }
    if (best < 0 || temperature <= 0.0) return best;
    std::vector<double> weights(static_cast<size_t>(count), 0.0);
    for (int i = 0; i < count; ++i) {
        if (mask == nullptr || mask[i]) {
            weights[static_cast<size_t>(i)] = std::exp((double(x[i]) - x[best]) / temperature);
        }
    }
    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    return dist(rng);
}

}  // namespace ahcrl_rt
"""


def render_submission(
    cpp_template: str,
    model_bytes: bytes,
    replacements: Mapping[str, str] | None = None,
) -> str:
    """Inject runtime snippet, custom placeholders, and Base91 model data into a C++ template."""
    source = cpp_template.replace("@AHCRL_RUNTIME@", CPP_RUNTIME_SNIPPET)
    if replacements:
        for key, value in replacements.items():
            source = source.replace(f"@{key}@", value)
    # Replace @MODEL_DATA@ last so arbitrary encoded characters cannot trigger placeholders.
    encoded = c_string_chunks(base91_encode(model_bytes))
    return source.replace("@MODEL_DATA@", encoded)
