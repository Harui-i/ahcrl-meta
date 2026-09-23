"""C-League 2026-2-open policy を q4 C++ 提出コードへ変換する。"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import torch

from ahcrl.contests.c_league2026_2_open.model import PPOModel

ROOT = Path(__file__).resolve().parents[3]
ALPHABET = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~"'
)

TENSORS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("policy.encoder.target_embedding.weight", (2, 8)),
    ("policy.encoder.occupied_embedding.weight", (2, 8)),
    ("policy.encoder.trunk.0.weight", (32, 18, 3, 3)),
    ("policy.encoder.trunk.1.weight", (32,)),
    ("policy.encoder.trunk.1.bias", (32,)),
    *(
        item
        for index in range(2)
        for item in (
            (f"policy.encoder.trunk.{3 + index}.layer_scale", (32,)),
            (f"policy.encoder.trunk.{3 + index}.depthwise.weight", (32, 1, 3, 3)),
            (f"policy.encoder.trunk.{3 + index}.depthwise.bias", (32,)),
            (f"policy.encoder.trunk.{3 + index}.norm.weight", (32,)),
            (f"policy.encoder.trunk.{3 + index}.norm.bias", (32,)),
            (f"policy.encoder.trunk.{3 + index}.pointwise.0.weight", (128, 32)),
            (f"policy.encoder.trunk.{3 + index}.pointwise.0.bias", (128,)),
            (f"policy.encoder.trunk.{3 + index}.pointwise.2.weight", (32, 128)),
            (f"policy.encoder.trunk.{3 + index}.pointwise.2.bias", (32,)),
        )
    ),
    ("policy.line_position_embedding.weight", (30, 32)),
    ("policy.line_encoder.stack.module.0.branch.layers.1.weight", (32, 32, 1, 3)),
    ("policy.action_type_embedding.weight", (5, 8)),
    ("policy.head.0.weight", (64, 104)),
    ("policy.head.0.bias", (64,)),
    ("policy.head.2.weight", (1, 64)),
    ("policy.head.2.output_gain", (1,)),
)


def base91(data: bytes) -> str:
    result: list[str] = []
    queue = bits = 0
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
            result.extend((ALPHABET[value % 91], ALPHABET[value // 91]))
    if bits:
        result.append(ALPHABET[queue % 91])
        if bits > 7 or queue > 90:
            result.append(ALPHABET[queue // 91])
    return "".join(result)


def chunks(value: str) -> str:
    result = []
    for start in range(0, len(value), 120):
        chunk = value[start : start + 120].replace("\\", "\\\\").replace('"', '\\"')
        result.append(f'    "{chunk}"')
    return "\n".join(result)


def pack(checkpoint: Path, channels: int, blocks: int) -> bytes:
    if channels != 32 or blocks != 2:
        raise ValueError("the q4 C++ backend currently supports channels=32, blocks=2")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    packed = bytearray(b"CL26Q4\x01") + struct.pack("<H", len(TENSORS))
    for name, shape in TENSORS:
        tensor = state.get(name)
        expected_count = 1
        for dimension in shape:
            expected_count *= dimension
        if not isinstance(tensor, torch.Tensor) or tensor.numel() != expected_count:
            raise ValueError(f"checkpoint tensor mismatch: {name}")
        values = tensor.float().contiguous().reshape(-1)
        count = values.numel()
        if count < 2048:
            packed += b"\x01" + struct.pack("<I", count)
            packed += values.to(torch.float16).numpy().tobytes()
            continue
        packed += b"\x00" + struct.pack("<I", count)
        codes, scales = bytearray(), bytearray()
        for start in range(0, count, 128):
            group = values[start : start + 128]
            scale = float(group.abs().max()) / 7.0 or 1.0
            scales += struct.pack("<e", scale)
            quantized = torch.clamp(torch.round(group / scale), -8, 7).to(torch.int8)
            for index in range(0, quantized.numel(), 2):
                lo = int(quantized[index]) & 15
                hi = int(quantized[index + 1]) & 15 if index + 1 < quantized.numel() else 0
                codes.append(lo | (hi << 4))
        packed += codes + scales
    return bytes(packed)


CPP = r"""#include <torch/torch.h>
#include <torch/nn/functional/conv.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using torch::Tensor;
namespace {
constexpr int N=30,C=32,A=121,G=8;
constexpr int SAMPLES=@SAMPLES@;
constexpr double TEMP=@TEMP@;
const string alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~\"";
const string packed_data=
@DATA@
;
vector<unsigned char> decode(const string&s){array<int,256>d;d.fill(-1);for(int i=0;i<91;i++)d[(unsigned char)alphabet[i]]=i;vector<unsigned char>o;int v=-1,b=0;unsigned q=0;for(unsigned char c:s){int x=d[c];if(x<0)continue;if(v<0)v=x;else{v+=x*91;q|=(unsigned)v<<b;b+=(v&8191)>88?13:14;while(b>=8){o.push_back(q&255);q>>=8;b-=8;}v=-1;}}if(v>=0)o.push_back((q|(v<<b))&255);return o;}
struct Reader{const vector<unsigned char>&d;size_t p=0;Reader(const vector<unsigned char>&x):d(x){const char m[]="CL26Q4";for(int i=0;i<6;i++)if(d.at(p++)!=(unsigned char)m[i])throw runtime_error("bad q4 magic");if(d.at(p++)!=1)throw runtime_error("bad q4 version");auto n=u16();if(n!=30)throw runtime_error("bad q4 tensor count");}uint16_t u16(){auto x=d.at(p)|uint16_t(d.at(p+1))<<8;p+=2;return x;}uint32_t u32(){uint32_t x=0;for(int i=0;i<4;i++)x|=uint32_t(d.at(p++))<<(8*i);return x;}float half(){uint16_t x=u16();c10::Half h;memcpy(&h,&x,2);return h;}Tensor take(vector<int64_t>shape){int mode=d.at(p++);uint32_t n=u32();int64_t want=1;for(auto x:shape)want*=x;if(n!=want)throw runtime_error("q4 shape");vector<float>v(n);if(mode==1){for(uint32_t i=0;i<n;i++)v[i]=half();}else if(mode==0){size_t cs=(n+1)/2,ss=(n+127)/128,at=p;p+=cs;vector<float>scale(ss);for(auto&x:scale)x=half();for(uint32_t i=0;i<n;i++){int q=(d[at+i/2]>>(4*(i&1)))&15;if(q>=8)q-=16;v[i]=q*scale[i/128];}}else throw runtime_error("q4 mode");return torch::from_blob(v.data(),shape,torch::kFloat32).clone();}};
Tensor conv(const Tensor&x,const Tensor&w,const Tensor&b,int groups,int pad){namespace F=torch::nn::functional;return F::conv2d(x,w,F::Conv2dFuncOptions().bias(b).groups(groups).padding(pad));}
Tensor seqconv(const Tensor&x,const Tensor&w){namespace F=torch::nn::functional;return F::conv2d(x,w,F::Conv2dFuncOptions().padding(vector<int64_t>{0,1}));}
Tensor lin(const Tensor&x,const Tensor&w,const Tensor&b=Tensor()){auto y=torch::matmul(x,w.t());return b.defined()?y+b:y;}
Tensor qgelu(const Tensor&x){return .5*x*(1+torch::erf(x/sqrt(2.0)));}
Tensor gn(const Tensor&x,const Tensor&w,const Tensor&b){auto z=x.view({x.size(0),G,C/G,N,N});auto m=z.mean({2,3,4},true);auto q=(z-m);z=q/torch::sqrt((q*q).mean({2,3,4},true)+1e-5);return z.view_as(x)*w.view({1,C,1,1})+b.view({1,C,1,1});}
struct Block{Tensor ls,dw,dwb,nw,nb,p1,p1b,p2,p2b;Tensor f(const Tensor&x)const{auto y=conv(x,dw,dwb,C,1).permute({0,2,3,1});auto m=y.mean(at::IntArrayRef{-1},true),q=y-m;y=q/torch::sqrt((q*q).mean(at::IntArrayRef{-1},true)+1e-5);y=lin(y,nw.diag(),nb);y=lin(qgelu(lin(y,p1,p1b)),p2,p2b)*ls;y=y.permute({0,3,1,2});return .5*x+.5*y;}};
struct Policy{Tensor te,oe,tw,gw,gb,lp,sw,at,hw,hb,rw,rg;vector<Block>bs;Policy(const vector<unsigned char>&d){Reader r(d);te=r.take({2,8});oe=r.take({2,8});tw=r.take({C,18,3,3});gw=r.take({C});gb=r.take({C});for(int i=0;i<2;i++){Block z;z.ls=r.take({C});z.dw=r.take({C,1,3,3});z.dwb=r.take({C});z.nw=r.take({C});z.nb=r.take({C});z.p1=r.take({128,C});z.p1b=r.take({128});z.p2=r.take({C,128});z.p2b=r.take({C});bs.push_back(move(z));}lp=r.take({N,C});sw=r.take({C,C,1,3});at=r.take({5,8});hw=r.take({64,104});hb=r.take({64});rw=r.take({1,64});rg=r.take({1});}
Tensor forward(const Tensor&t,const Tensor&o)const{auto e=[&](const Tensor&x,const Tensor&w){return w.index_select(0,x.reshape({-1}).to(torch::kLong)).view({1,N,N,-1}).permute({0,3,1,2});};auto co=torch::linspace(-1,1,N);auto yy=co.view({1,1,N,1}).expand({1,1,N,N}),xx=co.view({1,1,1,N}).expand({1,1,N,N});auto x=torch::cat({e(t,te),e(o,oe),yy,xx},1);x=torch::relu(gn(conv(x,tw,Tensor(),1,1),gw,gb));for(auto&b:bs)x=b.f(x);auto global=x.mean(at::IntArrayRef{2,3});auto left=x.permute({0,2,3,1}),right=left.flip({2}),top=x.permute({0,3,2,1}),bottom=top.flip({2});auto lines=torch::cat({left,right,top,bottom},1);lines=lines+lp.view({1,1,N,C});auto y=lines.flatten(0,1).transpose(1,2).unsqueeze(2);auto rms=torch::sqrt((y*y).mean(at::IntArrayRef{1},true)+1e-6);y=y/rms;y=torch::abs(seqconv(y,sw));y=y-y.mean(at::IntArrayRef{1},true);y=y.squeeze(2).transpose(1,2);auto f=torch::cat({y.mean(at::IntArrayRef{1}),y.amax(at::IntArrayRef{1})},1).view({1,120,64});auto z=torch::zeros({1,1,64});f=torch::cat({f,z},1);vector<int64_t> ids;for(int d=0;d<4;d++)for(int k=0;k<N;k++)ids.push_back(d);ids.push_back(4);auto typ=at.index_select(0,torch::tensor(ids,torch::kLong)).view({1,A,8});auto in=torch::cat({global.unsqueeze(1).expand({1,A,C}),f,typ},2);return (lin(qgelu(lin(in,hw,hb))/1.1289,rw)*rg).reshape({A});}};
struct State{array<array<bool,N>,N> target{},occ{};vector<pair<int,int>> ops;bool legal(int a)const{if(a==120)return true;int d=a/N,k=a%N;int r=d<2?k:(d==2?0:N-1),c=d<2?(d==0?0:N-1):k;return !occ[r][c];}void go(int a){int d=a/N,k=a%N;int r=d<2?k:(d==2?0:N-1),c=d<2?(d==0?0:N-1):k,dr=d==2?1:d==3?-1:0,dc=d==0?1:d==1?-1:0;while(0<=r+dr&&r+dr<N&&0<=c+dc&&c+dc<N&&!occ[r+dr][c+dc]){r+=dr;c+=dc;}occ[r][c]=true;ops.push_back({d,k});}long long score()const{int e=0,b=0;for(int r=0;r<N;r++)for(int c=0;c<N;c++){e+=target[r][c]&&!occ[r][c];b+=!target[r][c]&&occ[r][c];}return N*N-e-b+1;}};
Tensor board(const State&s,bool target){vector<float>x(N*N);for(int r=0;r<N;r++)for(int c=0;c<N;c++)x[r*N+c]=(target?s.target[r][c]:s.occ[r][c]);return torch::from_blob(x.data(),{1,N,N},torch::kFloat32).clone();}
State rollout(const State&initial,const Policy&p,mt19937&rng){State s=initial;for(int step=0;step<N*N;step++){auto l=p.forward(board(s,true),board(s,false)).contiguous();vector<double>w(A);double sum=0;for(int a=0;a<A;a++)if(s.legal(a)){w[a]=exp(double(l[a].item<float>())/TEMP);sum+=w[a];}int a=120;if(sum>0)a=discrete_distribution<int>(w.begin(),w.end())(rng);if(a==120)break;s.go(a);}return s;}
}
int main(){ios::sync_with_stdio(false);cin.tie(nullptr);torch::NoGradGuard no_grad;at::set_num_threads(1);int n; if(!(cin>>n)||n!=N)return 0;State initial;string row;for(int r=0;r<N;r++){cin>>row;for(int c=0;c<N;c++)initial.target[r][c]=row[c]=='o';}Policy p(decode(packed_data));mt19937 rng(random_device{}());State best=initial;for(int i=0;i<SAMPLES;i++){auto s=rollout(initial,p,rng);if(i==0||s.score()>best.score())best=move(s);}for(auto[d,k]:best.ops)cout<<d<<' '<<k<<'\n';}
"""


def latest_run() -> Path:
    runs = [
        path
        for path in (ROOT / "contests/c-league2026-2-open/artifacts/ppo").glob("run_*")
        if (path / "checkpoint_latest.pt").exists()
    ]
    if not runs:
        raise FileNotFoundError("no completed C-League PPO run")
    return max(runs, key=lambda path: path.stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    if args.samples <= 0 or args.temperature <= 0:
        parser.error("samples and temperature must be positive")
    run_dir = args.run_dir or latest_run()
    config: dict[str, Any] = json.loads((run_dir / "config.json").read_text())
    checkpoint = args.checkpoint or run_dir / "checkpoint_latest.pt"
    output = args.output or run_dir / "submit_q4.cpp"
    # Instantiation makes architecture incompatibilities fail before packing.
    PPOModel(int(config["model_channels"]), int(config["model_blocks"]))
    payload = pack(checkpoint, int(config["model_channels"]), int(config["model_blocks"]))
    source = CPP.replace("@DATA@", chunks(base91(payload)))
    source = source.replace("@SAMPLES@", str(args.samples)).replace(
        "@TEMP@", repr(args.temperature)
    )
    output.write_text(source)
    print(f"checkpoint={checkpoint}")
    print(f"q4_packed_bytes={len(payload)}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
