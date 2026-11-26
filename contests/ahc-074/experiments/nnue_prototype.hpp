#pragma once
// Untrained timing prototype, NOT a solver or a quality comparison.
// 4-window groups are independent under the fixed paper design. Each group has
// a sum of target-conditioned adjacent-paper-pair embeddings and a 256->32->144
// head. One insertion changes <=6 adjacency edges and only one group's logits.
// Scripted actions come from the real teacher dataset; predictions don't drive
// the trajectory. No Rust IPC, input/output, or actual environment cost is timed.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int H = 256, M = 32, L = 12, G = 16, E = 25 * 25 * 16;
using Acc = std::array<int32_t, H>;
using Order = std::array<int, L>;
using Targets = std::array<int, G>;
struct Event { Targets target{}; int group{}, paper{}, depth{}; };
struct Trace {
    std::array<std::array<int, L>, G> codes{}, opaque{};
    std::array<Order, G> initial{};
    std::vector<Event> events;
};
uint32_t u32(const std::vector<uint8_t>& b, size_t o) {
    return uint32_t(b[o]) | uint32_t(b[o+1]) << 8 | uint32_t(b[o+2]) << 16 | uint32_t(b[o+3]) << 24;
}
int group_of(int k) { return k < 64 ? k / 4 : (k - 64) / 8; }
int local_of(int k) { return k < 64 ? k % 4 : 4 + (k - 64) % 8; }
int global_of(int g, int k) { return k < 4 ? g * 4 + k : 64 + g * 8 + k - 4; }
Trace load(const std::string& path, int limit) {
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
    if (b.size() < 12317 || std::string(b.begin(), b.begin()+8) != "A74TD001")
        throw std::runtime_error("invalid teacher data");
    constexpr size_t plates = 17 + 12, samples = plates + 192 * 64, stride = 276;
    int count = std::min<int>(u32(b, 17+8), limit);
    if (count < 1 || b.size() < samples + count * stride) throw std::runtime_error("truncated samples");
    Trace t;
    for (int g = 0; g < G; ++g) {
        for (int k = 0; k < L; ++k) {
            int black=0, mask=0;
            for (int j=0; j<4; ++j) {
                int color=b[plates + global_of(g,k)*64 + g*4+j];
                if (color==2) black |= 1 << j;
                if (color) mask |= 1 << j;
            }
            int code;
            if (mask==15) code=black;
            else if (std::popcount(unsigned(mask))==1)
                code=16+2*std::countr_zero(unsigned(mask))+int(black!=0);
            else throw std::runtime_error("prototype requires frequent_four design");
            t.codes[g][k]=code; t.opaque[g][k]=mask; t.initial[g][k]=k;
        }
        std::sort(t.initial[g].begin(), t.initial[g].end(), [&](int a,int c) {
            return b[samples+global_of(g,a)] < b[samples+global_of(g,c)];
        });
    }
    for (int i=0; i<count; ++i) {
        size_t s=samples+i*stride;
        Event e;
        for (int g=0;g<G;++g) for (int j=0;j<4;++j) e.target[g] |= b[s+192+g*4+j] << j;
        uint32_t action=u32(b,s+stride-4);
        int paper=action/192, depth=action%192;
        if (paper>=192) throw std::runtime_error("unexpected Finish in teacher data");
        e.group=group_of(paper); e.paper=local_of(paper);
        for (int k=0;k<L;++k) {
            int other=global_of(e.group,k);
            if (other!=paper && b[s+other] - int(b[s+other]>b[s+paper]) < depth) ++e.depth;
        }
        t.events.push_back(e);
    }
    return t;
}
struct Weights {
    std::vector<int16_t> edges;
    std::array<int16_t,16*H> target{};
    std::array<float,M*H> w1{};
    std::array<float,L*L*M> w2{};
    Weights():edges(E*H) {
        std::mt19937 rng(7);
        for (auto& x:edges) x=int(rng()%255)-127;
        for (auto& x:target) x=int(rng()%255)-127;
        for (auto& x:w1) x=float(int(rng()%2001)-1000)*0.0001f;
        for (auto& x:w2) x=float(int(rng()%2001)-1000)*0.0001f;
    }
};
std::array<int,L+1> edge_ids(const Order& order,const std::array<int,L>& codes,int target) {
    std::array<int,L+1> ids{};
    int previous=24;
    for(int i=0;i<L;++i) { int code=codes[order[i]]; ids[i]=(target*25+previous)*25+code; previous=code; }
    ids[L]=(target*25+previous)*25+24;
    return ids;
}
void accumulate(Acc& acc,const std::array<int,L+1>& ids,const Weights& w) {
    acc.fill(0);
    for(int e:ids) for(int h=0;h<H;++h) acc[h]+=w.edges[e*H+h];
}
void update(Acc& acc,const std::array<int,L+1>& oldids,const std::array<int,L+1>& newids,const Weights& w) {
    // Repeated identical patterns are possible, so compare multisets of edges.
    std::array<bool,L+1> used{};
    for(int old:oldids) {
        int match=-1;
        for(int j=0;j<=L;++j) if(!used[j] && newids[j]==old) {match=j;break;}
        if(match>=0) used[match]=true;
        else for(int h=0;h<H;++h) acc[h]-=w.edges[old*H+h];
    }
    for(int j=0;j<=L;++j) if(!used[j]) for(int h=0;h<H;++h) acc[h]+=w.edges[newids[j]*H+h];
}
struct Prediction { float score{}; int action{}; };
Prediction head(const Acc& acc,int target,const Order& order,const std::array<int,L>& opaque,const Weights& w) {
    std::array<float,H> input{};
    for(int h=0;h<H;++h) input[h]=std::clamp(float(acc[h]+w.target[target*H+h])/512.f,0.f,1.f);
    std::array<float,M> hidden{};
    for(int m=0;m<M;++m) {
        float sum=0;
        for(int h=0;h<H;++h) sum+=input[h]*w.w1[m*H+h];
        hidden[m]=std::max(sum,0.f);
    }
    std::array<bool,L> visible{};
    int covered=0;
    for(int p:order) { visible[p]=(opaque[p]&~covered)!=0; covered|=opaque[p]; }
    Prediction best{-1e30f,0};
    for(int a=0;a<L*L;++a) if(visible[a/L]) {
        float score=0;
        for(int m=0;m<M;++m) score+=hidden[m]*w.w2[a*M+m];
        if(score>best.score) best={score,a};
    }
    return best;
}
struct State {
    std::array<Order,G> orders;
    std::array<Acc,G> accs{};
    std::array<Prediction,G> best{};
    Targets target{};
    std::array<bool,G> dirty{};
    explicit State(const Trace& t,const Weights& w):orders(t.initial) {
        target.fill(-1); dirty.fill(true);
        (void)w;
    }
};
double run(const Trace& t,const Weights& w,int batch,int repeats,int mode,bool verify) {
    double checksum=0;
    for(int rep=0;rep<repeats;++rep) {
        std::vector<State> states;
        states.reserve(batch);
        for(int b=0;b<batch;++b) states.emplace_back(t,w);
        for(const Event& e:t.events) for(auto& s:states) {
            for(int g=0;g<G;++g) if(mode==0 || s.dirty[g] || s.target[g]!=e.target[g]) {
                if(mode!=2 || s.target[g]!=e.target[g]) accumulate(s.accs[g],edge_ids(s.orders[g],t.codes[g],e.target[g]),w);
                s.best[g]=head(s.accs[g],e.target[g],s.orders[g],t.opaque[g],w);
                s.target[g]=e.target[g]; s.dirty[g]=false;
            }
            auto chosen=std::max_element(s.best.begin(),s.best.end(),[](const auto& x,const auto& y) {return x.score<y.score;});
            checksum+=chosen->score + chosen->action*0.00001 + (chosen-s.best.begin())*0.0001;
            int g=e.group;
            auto before=edge_ids(s.orders[g],t.codes[g],e.target[g]);
            Order next{};int p=0;
            for(int k:s.orders[g]) if(k!=e.paper) next[p++]=k;
            for(int i=L-1;i>e.depth;--i) next[i]=next[i-1];
            next[e.depth]=e.paper;
            s.orders[g]=next;
            if(mode==2) update(s.accs[g],before,edge_ids(next,t.codes[g],e.target[g]),w);
            s.dirty[g]=true;
            if(verify && mode==2) {
                Acc exact;accumulate(exact,edge_ids(next,t.codes[g],e.target[g]),w);
                if(exact!=s.accs[g]) throw std::runtime_error("incremental accumulator mismatch");
            }
        }
    }
    return checksum;
}
