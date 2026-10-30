"""Export an AHC072 PPO checkpoint as a self-contained LibTorch C++ submission."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import copy
import io
import math
import struct
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from ahcrl.contests.ahc072.encoder import (
    COMPACT_ACTION_MASK_SIZE,
    MAX_BOARD_SIZE,
    MAX_STACK_HEIGHT,
)
from ahcrl.contests.ahc072.model import ARCHITECTURE, PPOModel

BASE91_ALPHABET = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~"'
)


class ExportPolicy(nn.Module):
    """Compute the shared actor context once, then evaluate the sampled source."""

    def __init__(self, model: PPOModel) -> None:
        super().__init__()
        self.policy = model.policy
        self.history_length = model.history_length

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        mask: torch.Tensor,
        history: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if self.history_length:
            return cast(Any, self.policy).actor_context(floor, nests, stacks, mask, history)
        return self.policy.actor_context(floor, nests, stacks, mask)

    def conditional(
        self,
        floor: torch.Tensor,
        source: torch.Tensor,
        context: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return self.policy.policy_logits_from_context(floor, source, context)[1]


def load_policy(checkpoint: Path) -> tuple[ExportPolicy, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("unsupported PPO checkpoint format")
    config, state = payload.get("config"), payload.get("model")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("checkpoint must contain config and model weights")
    model = PPOModel(
        architecture=str(config.get("model_architecture", ARCHITECTURE)),
        channels=int(config.get("model_channels", 64)),
        blocks=int(config.get("model_blocks", 4)),
        attention_blocks=int(config.get("model_attention_blocks", 2)),
        attention_heads=int(config.get("model_attention_heads", 4)),
        context=str(config.get("model_context", "none")),
        history_length=int(config.get("model_history_length", 0)),
    ).float()
    model.load_state_dict(state, strict=True)
    return ExportPolicy(model.eval()).eval(), config


def trace_policy(policy: ExportPolicy) -> Any:
    # Fixed batch=1, padded board and compact mask match the C++ input layout.
    floor = torch.ones((1, MAX_BOARD_SIZE, MAX_BOARD_SIZE), dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    stacks = torch.zeros((1, MAX_STACK_HEIGHT, MAX_BOARD_SIZE, MAX_BOARD_SIZE), dtype=torch.uint8)
    stacks[0, 0, 0, 0] = 1
    mask = torch.zeros((1, COMPACT_ACTION_MASK_SIZE), dtype=torch.uint8)
    mask[0, 0] = mask[0, MAX_BOARD_SIZE**2] = 1
    history = torch.full((1, policy.history_length), -1, dtype=torch.int32)
    inputs = (floor, nests, stacks, mask, history)
    source = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        context = policy(*inputs)
        traced = torch.jit.trace_module(
            policy,
            {"forward": inputs, "conditional": (floor, source, context)},
            strict=False,
        )
    return traced


def export_torchscript(policy: ExportPolicy) -> bytes:
    frozen = torch.jit.freeze(trace_policy(policy), preserved_attrs=["conditional"])
    buffer = io.BytesIO()
    torch.jit.save(frozen, buffer)
    return buffer.getvalue()


Q4_MAGIC = b"AHC072Q4\x01"
Q4_GROUP_SIZE = 128
Q4_MIN_VALUES = 2048


def pack_q4_tensor(tensor: torch.Tensor) -> bytes:
    """Use the AHC061 grouped signed-int4 format, with small tensors in FP16."""
    values = tensor.detach().cpu().float().contiguous().reshape(-1)
    n = values.numel()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("cannot quantize non-finite weights")
    if n < Q4_MIN_VALUES:
        half = values.to(torch.float16)
        if not bool(torch.isfinite(half).all()):
            raise ValueError("weights exceed FP16 range")
        return b"\x01" + half.numpy().astype("<f2").tobytes()
    codes = bytearray()
    scales = bytearray()
    for start in range(0, n, Q4_GROUP_SIZE):
        group = values[start : start + Q4_GROUP_SIZE]
        scale = float(group.abs().max()) / 7.0 or 1.0
        scales += struct.pack("<e", scale)
        quantized = torch.clamp(torch.round(group / scale), -8, 7).to(torch.int16) & 15
        if quantized.numel() % 2:
            quantized = torch.cat((quantized, torch.zeros(1, dtype=torch.int16)))
        packed = (quantized[::2] | (quantized[1::2] << 4)).to(torch.uint8)
        codes += packed.numpy().tobytes()
    return b"\x00" + codes + scales


def export_q4_torchscript(policy: ExportPolicy) -> bytes:
    """Save a weightless traced graph and separately packed named actor weights.

    Never freeze before extracting weights: freezing would embed FP32 constants
    in the graph and defeat the size reduction. Work on a copy to preserve policy.
    """
    traced = trace_policy(copy.deepcopy(policy))
    parameters = list(traced.named_parameters())
    weights = bytearray(struct.pack("<I", len(parameters)))
    for name, parameter in parameters:
        encoded_name = name.encode("utf-8")
        weights += struct.pack("<H", len(encoded_name)) + encoded_name
        shape = tuple(parameter.shape)
        weights += struct.pack("<B", len(shape))
        for size in shape:
            weights += struct.pack("<I", size)
        weights += pack_q4_tensor(parameter)
        # Tensor.data replacement discards storage without changing GetAttr names.
        parameter.data = torch.empty(0, dtype=torch.float32)
    graph = io.BytesIO()
    torch.jit.save(traced, graph)
    skeleton = graph.getvalue()
    return Q4_MAGIC + struct.pack("<I", len(skeleton)) + skeleton + weights


def base91_encode(data: bytes) -> str:
    out: list[str] = []
    queue = bits = 0
    for byte in data:
        queue |= byte << bits
        bits += 8
        if bits > 13:
            value = queue & 8191
            count = 13 if value > 88 else 14
            value = queue & ((1 << count) - 1)
            queue >>= count
            bits -= count
            out.extend((BASE91_ALPHABET[value % 91], BASE91_ALPHABET[value // 91]))
    if bits:
        out.append(BASE91_ALPHABET[queue % 91])
        if bits > 7 or queue > 90:
            out.append(BASE91_ALPHABET[queue // 91])
    return "".join(out)


def c_string_chunks(value: str, width: int = 120) -> str:
    chunks = []
    for start in range(0, len(value), width):
        chunk = value[start : start + width]
        chunk = chunk.replace("\\", "\\\\").replace('"', '\\"').replace("?", "\\?")
        chunks.append(f'    "{chunk}"')
    return "\n".join(chunks)


CPP_TEMPLATE = r"""// Generated AHC072 policy: embedded CPU FP32 TorchScript.
#include <ATen/Parallel.h>
#include <torch/script.h>
#include <torch/library.h>
#include <unordered_map>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>
// Native implementation of the v15 floor-distance operator embedded in TorchScript.
static torch::Tensor ahc072_bfs_distances(torch::Tensor floor, torch::Tensor nests) {
    auto f=floor.to(torch::kCPU,torch::kUInt8).contiguous();
    auto n=nests.to(torch::kCPU,torch::kUInt8).contiguous();
    const int batch=f.size(0),height=f.size(1),width=f.size(2),area=height*width;
    auto result=torch::full({batch,12,height,width},400,torch::TensorOptions().dtype(torch::kInt16));
    const auto* fp=f.data_ptr<uint8_t>();const auto* np=n.data_ptr<uint8_t>();
    auto* out=result.data_ptr<int16_t>();
    static std::unordered_map<std::string,torch::Tensor> cache;
    for(int b=0;b<batch;++b){
        const auto* board=fp+b*area;const auto* goals=np+b*area;
        std::string key=std::to_string(height)+","+std::to_string(width)+":";
        key.append(reinterpret_cast<const char*>(board),area);
        key.append(reinterpret_cast<const char*>(goals),area);
        auto it=cache.find(key);
        if(it==cache.end()){
            auto distances=torch::full({12,area},400,torch::TensorOptions().dtype(torch::kInt16));
            auto* d=distances.data_ptr<int16_t>();
            std::vector<int> queue(area);
            constexpr int dr[4]={-1,1,0,0},dc[4]={0,0,-1,1};
            for(int goal=0;goal<area;++goal){
                int color=goals[goal];if(color<1||color>12||!board[goal])continue;
                auto* color_dist=d+(color-1)*area;
                color_dist[goal]=0;int begin=0,end=1;queue[0]=goal;
                while(begin<end){
                    int cell=queue[begin++],r=cell/width,c=cell%width;
                    for(int dir=0;dir<4;++dir){
                        int rr=r+dr[dir],cc=c+dc[dir];
                        if(rr<0||rr>=height||cc<0||cc>=width)continue;
                        int next=rr*width+cc;
                        if(board[next]&&color_dist[next]==400){
                            color_dist[next]=color_dist[cell]+1;queue[end++]=next;
                        }
                    }
                }
            }
            if(cache.size()>=32768)cache.clear();
            it=cache.emplace(std::move(key),distances).first;
        }
        std::copy_n(it->second.data_ptr<int16_t>(),12*area,out+b*12*area);
    }
    return result.to(floor.device());
}
TORCH_LIBRARY(ahcrl, m) {
    m.def("ahc072_bfs_distances(Tensor floor, Tensor nests) -> Tensor",&ahc072_bfs_distances);
}

using namespace std;
namespace {
constexpr int SIDE=20, AREA=400, HEIGHT=8, PARAMETERS=144, MASK_SIZE=944;
constexpr int HISTORY=@HISTORY@, MAX_OPERATIONS=@MAX_OPERATIONS@;
constexpr double TEMPERATURE=@TEMPERATURE@;
const string alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~\"";
const string model_data=
@MODEL@
;
vector<unsigned char> decode(const string& s) {
    array<int,256> table; table.fill(-1);
    for(int i=0;i<91;++i) table[(unsigned char)alphabet[i]]=i;
    vector<unsigned char> out;
    int value=-1,bits=0; unsigned int queue=0;
    for(unsigned char ch:s) {
        int x=table[ch]; if(x<0) continue;
        if(value<0) value=x;
        else {
            value+=x*91; queue|=(unsigned)value<<bits;
            bits+=(value&8191)>88?13:14;
            while(bits>=8) {out.push_back(queue&255); queue>>=8; bits-=8;}
            value=-1;
        }
    }
    if(value>=0) out.push_back((queue|(value<<bits))&255);
    return out;
}
struct Board {
    int n=0;
    vector<unsigned char> floor=vector<unsigned char>(AREA), nests=vector<unsigned char>(AREA);
    array<vector<unsigned char>,AREA> towers;
    vector<unsigned char> stacks=vector<unsigned char>(HEIGHT*AREA);
    vector<unsigned char> mask=vector<unsigned char>(MASK_SIZE);
    array<array<unsigned char,PARAMETERS>,AREA> legal{};
    vector<int32_t> history=vector<int32_t>(HISTORY,-1);
    static constexpr int dr[4]={-1,1,0,0}, dc[4]={0,0,-1,1};
    void encode() {
        fill(stacks.begin(),stacks.end(),0);
        fill(mask.begin(),mask.end(),0);
        for(int p=0;p<AREA;++p) {
            legal[p].fill(0);
            int h=towers[p].size();
            for(int z=0;z<h;++z) stacks[z*AREA+p]=towers[p][z];
            for(int keep=0;keep<h;++keep) for(int d=0;d<4;++d) {
                for(int length=1;length<=keep+1;++length) {
                    int r=p/SIDE+dr[d]*length,c=p%SIDE+dc[d]*length;
                    if(r<0||r>=n||c<0||c>=n||!floor[r*SIDE+c]) break;
                    if((int)towers[r*SIDE+c].size()+h-keep>HEIGHT) continue;
                    int param=2*keep*(keep+1)+d*(keep+1)+length-1;
                    legal[p][param]=1; mask[p]=1; mask[AREA+p]=keep+1;
                }
            }
        }
    }
    void apply(int p,int parameter) {
        int keep=0;
        while(parameter>=2*(keep+1)*(keep+2)) ++keep;
        int local=parameter-2*keep*(keep+1),d=local/(keep+1),length=local%(keep+1)+1;
        int q=(p/SIDE+dr[d]*length)*SIDE+p%SIDE+dc[d]*length;
        cout<<p/SIDE<<' '<<p%SIDE<<' '<<keep<<' '<<"UDLR"[d]<<' '<<length<<'\n';
        for(int z=(int)towers[p].size()-1;z>=keep;--z) towers[q].push_back(towers[p][z]);
        towers[p].resize(keep);
        for(int cell:{p,q}) while(!towers[cell].empty()&&nests[cell]&&towers[cell].back()==nests[cell]) towers[cell].pop_back();
        for(int i=HISTORY-1;i>0;--i) history[i]=history[i-1];
        if(HISTORY) history[0]=p*PARAMETERS+parameter;
    }
};
template<class T> torch::Tensor tensor(vector<T>& data,initializer_list<int64_t> shape,torch::ScalarType type) {
    return torch::from_blob(data.data(),shape,torch::TensorOptions().dtype(type));
}
int select(const torch::Tensor& logits,const unsigned char* mask,int count,mt19937& rng) {
    auto values=logits.to(torch::kCPU).to(torch::kFloat32).contiguous();
    const float* x=values.data_ptr<float>();
    int best=-1;
    for(int i=0;i<count;++i) if(mask[i]&&(best<0||x[i]>x[best])) best=i;
    if(best<0||TEMPERATURE==0) return best;
    vector<double> weights(count,0);
    for(int i=0;i<count;++i) if(mask[i]) weights[i]=exp((double(x[i])-x[best])/TEMPERATURE);
    discrete_distribution<int> distribution(weights.begin(),weights.end());
    return distribution(rng);
}
}
int main() {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    at::set_num_threads(1); at::set_num_interop_threads(1);
    Board b; int colors;
    if(!(cin>>b.n>>colors)) return 0;
    for(int r=0;r<b.n;++r) {
        string row; cin>>row;
        for(int c=0;c<b.n;++c) {
            int p=r*SIDE+c; char ch=row[c]; b.floor[p]=ch!='#';
            if(ch>='a'&&ch<='l') b.towers[p].push_back(ch-'a'+1);
            if(ch>='A'&&ch<='L') b.nests[p]=ch-'A'+1;
        }
    }
    auto bytes=decode(model_data);
    string data((char*)bytes.data(),bytes.size()); istringstream stream(data);
    auto module=torch::jit::load(stream,torch::kCPU);
    torch::NoGradGuard guard;
    mt19937 rng(@SEED@);
    auto floor=tensor(b.floor,{1,SIDE,SIDE},torch::kUInt8);
    auto nests=tensor(b.nests,{1,SIDE,SIDE},torch::kUInt8);
    auto stacks=tensor(b.stacks,{1,HEIGHT,SIDE,SIDE},torch::kUInt8);
    auto mask=tensor(b.mask,{1,MASK_SIZE},torch::kUInt8);
    auto history=HISTORY?tensor(b.history,{1,HISTORY},torch::kInt32):torch::empty({1,0},torch::kInt32);
    for(int step=0;step<MAX_OPERATIONS;++step) {
        b.encode();
        if(find(b.mask.begin(),b.mask.begin()+AREA,1)==b.mask.begin()+AREA) break;
        auto context=module.forward({floor,nests,stacks,mask,history});
        int source=select(context.toTuple()->elements()[0].toTensor(),b.mask.data(),AREA,rng);
        auto source_id=torch::full({1},source,torch::kInt64);
        auto conditional=module.get_method("conditional")({floor,source_id,context}).toTensor();
        int parameter=select(conditional,b.legal[source].data(),PARAMETERS,rng);
        if(parameter<0) break;
        b.apply(source,parameter);
    }
    return 0;
}
"""


Q4_CPP_LOADER = r"""struct Q4Reader {
    const vector<unsigned char>& data;
    size_t pos=0;
    unsigned char byte() { return data.at(pos++); }
    uint16_t u16() { uint16_t x=byte(); return x|(uint16_t(byte())<<8); }
    uint32_t u32() {
        uint32_t x=0;
        for(int i=0;i<4;++i) x|=uint32_t(byte())<<(8*i);
        return x;
    }
    string text(size_t n) {
        if(pos>data.size()||n>data.size()-pos) throw runtime_error("truncated q4 payload");
        string value(reinterpret_cast<const char*>(data.data()+pos),n);
        pos+=n; return value;
    }
    float half() {
        uint16_t bits=u16(); c10::Half value;
        memcpy(&value,&bits,sizeof(bits)); return float(value);
    }
    torch::Tensor tensor() {
        int dimensions=byte(); vector<int64_t> shape;
        int64_t count=1;
        for(int i=0;i<dimensions;++i) {
            int64_t size=u32(); shape.push_back(size); count*=size;
        }
        int mode=byte(); vector<float> values(count);
        if(mode==1) {
            for(float& value:values) value=half();
        } else if(mode==0) {
            size_t codes=pos; text((count+1)/2);
            vector<float> scales((count+127)/128);
            for(float& scale:scales) scale=half();
            for(int64_t i=0;i<count;++i) {
                int code=(data.at(codes+i/2)>>(4*(i&1)))&15;
                if(code>=8) code-=16;
                values[i]=code*scales[i/128];
            }
        } else throw runtime_error("bad q4 tensor mode");
        return torch::from_blob(values.data(),shape,torch::kFloat32).clone();
    }
};
torch::jit::Module load_q4(const vector<unsigned char>& bytes) {
    Q4Reader reader{bytes};
    if(reader.text(9)!=string("AHC072Q4\x01",9)) throw runtime_error("bad q4 magic/version");
    auto graph_size=reader.u32();
    istringstream stream(reader.text(graph_size));
    auto module=torch::jit::load(stream,torch::kCPU);
    unordered_map<string,torch::Tensor> parameters;
    for(const auto& item:module.named_parameters(true)) parameters.emplace(item.name,item.value);
    uint32_t count=reader.u32();
    if(count!=parameters.size()) throw runtime_error("q4 parameter count mismatch");
    torch::NoGradGuard guard;
    for(uint32_t i=0;i<count;++i) {
        auto name_size=reader.u16(); auto name=reader.text(name_size);
        auto item=parameters.find(name);
        if(item==parameters.end()) throw runtime_error("unknown or duplicate q4 parameter: "+name);
        item->second.set_data(reader.tensor()); parameters.erase(item);
    }
    if(reader.pos!=bytes.size()) throw runtime_error("q4 trailing data");
    module.eval();
    return torch::jit::freeze_module(module,{"conditional"});
}
"""


def render_cpp(
    model_bytes: bytes,
    *,
    history_length: int,
    temperature: float,
    max_operations: int,
    seed: int,
    quantized_q4: bool = False,
) -> str:
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if not 1 <= max_operations <= 100_000:
        raise ValueError("max_operations must be in 1..100000")
    if not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("seed must be in 0..4294967295")
    values = {
        "MODEL": c_string_chunks(base91_encode(model_bytes)),
        "HISTORY": str(history_length),
        "TEMPERATURE": repr(temperature),
        "MAX_OPERATIONS": str(max_operations),
        "SEED": f"{seed}u",
    }
    source = CPP_TEMPLATE
    if quantized_q4:
        source = source.replace(
            "embedded CPU FP32 TorchScript.", "embedded grouped Q4 weights and TorchScript graph."
        )
        source = source.replace(
            "#include <torch/script.h>",
            "#include <torch/script.h>\n#include <torch/csrc/jit/passes/freeze_module.h>"
            "\n#include <cstring>\n#include <stdexcept>\n#include <unordered_map>",
        )
        source = source.replace("struct Board {", Q4_CPP_LOADER + "\nstruct Board {")
        source = source.replace(
            "    string data((char*)bytes.data(),bytes.size()); istringstream stream(data);\n"
            "    auto module=torch::jit::load(stream,torch::kCPU);",
            "    auto module=load_q4(bytes);",
        )
    # Replace metadata first: arbitrary model text can contain placeholder-like strings.
    for name in ("HISTORY", "TEMPERATURE", "MAX_OPERATIONS", "SEED", "MODEL"):
        source = source.replace(f"@{name}@", values[name])
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="default: <checkpoint stem>_submit.cpp")
    parser.add_argument("--temperature", type=float, help="default: checkpoint eval_temperature")
    parser.add_argument(
        "--max-operations", type=int, help="default: checkpoint eval_max_operations"
    )
    parser.add_argument(
        "--quantized-q4", action="store_true", help="embed grouped 4-bit actor weights"
    )
    parser.add_argument("--seed", type=int, default=0, help="sampling RNG seed embedded in C++")
    args = parser.parse_args()
    if args.temperature is not None and (
        not math.isfinite(args.temperature) or args.temperature < 0
    ):
        parser.error("--temperature must be finite and non-negative")
    torch.set_num_threads(1)
    policy, config = load_policy(args.checkpoint)
    temperature = (
        args.temperature
        if args.temperature is not None
        else float(config.get("eval_temperature", 0))
    )
    max_operations = (
        args.max_operations
        if args.max_operations is not None
        else int(config.get("eval_max_operations", config.get("max_operations", 100_000)))
    )
    # Validate options before tracing or creating output files.
    render_cpp(
        b"",
        history_length=policy.history_length,
        temperature=temperature,
        max_operations=max_operations,
        seed=args.seed,
    )
    model_bytes = export_q4_torchscript(policy) if args.quantized_q4 else export_torchscript(policy)
    source = render_cpp(
        model_bytes,
        quantized_q4=args.quantized_q4,
        history_length=policy.history_length,
        temperature=temperature,
        max_operations=max_operations,
        seed=args.seed,
    )
    suffix = "_submit_q4.cpp" if args.quantized_q4 else "_submit.cpp"
    output = args.output or args.checkpoint.with_name(f"{args.checkpoint.stem}{suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source)
    print(f"checkpoint={args.checkpoint}")
    print(f"temperature={temperature} max_operations={max_operations} seed={args.seed}")
    format_name = "q4_packed" if args.quantized_q4 else "torchscript"
    print(f"{format_name}_bytes={len(model_bytes)} cpp_bytes={len(source.encode())}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
