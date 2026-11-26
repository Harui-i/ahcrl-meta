// CPU batch throughput of the same untrained local NNUE prototype.
// Sync: persistent OpenMP team, barrier after every environment batch step.
// Independent: each environment runs its complete trace without per-step barrier.
#include "nnue_prototype.hpp"
#include <omp.h>

struct Case {
    State state;
    int offset;
    Case(const Trace& trace,const Weights& weights,int off):state(trace,weights),offset(off) {}
};

float step_case(Case& c,const Trace& trace,const Weights& w,int time_index) {
    auto& s=c.state;
    const Event& e=trace.events[c.offset+time_index];
    for(int g=0;g<G;++g) if(s.dirty[g] || s.target[g]!=e.target[g]) {
        if(s.target[g]!=e.target[g])
            accumulate(s.accs[g],edge_ids(s.orders[g],trace.codes[g],e.target[g]),w);
        s.best[g]=head(s.accs[g],e.target[g],s.orders[g],trace.opaque[g],w);
        s.target[g]=e.target[g];s.dirty[g]=false;
    }
    auto chosen=std::max_element(s.best.begin(),s.best.end(),[](const auto& x,const auto& y) {return x.score<y.score;});
    float result=chosen->score+chosen->action*0.00001f+(chosen-s.best.begin())*0.0001f;
    int g=e.group;
    auto before=edge_ids(s.orders[g],trace.codes[g],e.target[g]);
    Order next{};int p=0;
    for(int k:s.orders[g]) if(k!=e.paper) next[p++]=k;
    for(int i=L-1;i>e.depth;--i) next[i]=next[i-1];
    next[e.depth]=e.paper;
    s.orders[g]=next;
    update(s.accs[g],before,edge_ids(next,trace.codes[g],e.target[g]),w);
    s.dirty[g]=true;
    return result;
}

std::vector<Case> make_cases(const Trace& trace,const Weights& w,int batch,int steps) {
    std::vector<Case> cases;
    cases.reserve(batch);
    // Diversify cases by starting at different points on the real trajectory.
    // Advance once outside timed regions to obtain the exact initial state.
    for(int b=0;b<batch;++b) {
        int offset=(b*37)%(int(trace.events.size())-steps);
        cases.emplace_back(trace,w,0);
        for(int t=0;t<offset;++t) step_case(cases.back(),trace,w,t);
        cases.back().offset=offset;
    }
    return cases;
}

int main(int argc,char** argv) {
    if(argc<3) {std::cerr<<"teacher.bin output.jsonl [batch ...]\n";return 2;}
    auto trace=load(argv[1],4096);
    Weights weights;
    // Verify cached outputs against full recomputation on diversified states.
    auto checks=make_cases(trace,weights,4,128);
    for(auto& c:checks) for(int t=0;t<128;++t) {
        std::array<Prediction,G> exact{};
        const auto& event=trace.events[c.offset+t];
        for(int g=0;g<G;++g) {
            Acc acc;accumulate(acc,edge_ids(c.state.orders[g],trace.codes[g],event.target[g]),weights);
            exact[g]=head(acc,event.target[g],c.state.orders[g],trace.opaque[g],weights);
        }
        step_case(c,trace,weights,t);
        for(int g=0;g<G;++g) if(exact[g].action!=c.state.best[g].action || exact[g].score!=c.state.best[g].score)
            throw std::runtime_error("cached and full predictions differ");
    }
    std::cerr<<"verified 512 diversified states against full recomputation\n";
    const int steps=128;
    std::vector<int> batches;
    for(int i=3;i<argc;++i) batches.push_back(std::stoi(argv[i]));
    if(batches.empty()) batches={1,150,512,1024,4096};
    std::ofstream out(argv[2]);
    for(int batch:batches) {
        auto initial=make_cases(trace,weights,batch,steps);
        for(int threads:{1,6,12}) {
            if(threads>batch) continue;
            for(int sync:{0,1}) {
                std::vector<double> timings;
                double checksum=0;
                for(int rep=0;rep<3;++rep) {
                    auto cases=initial;
                    auto start=std::chrono::steady_clock::now();
                    if(sync) {
                        #pragma omp parallel num_threads(threads) reduction(+:checksum)
                        {
                            for(int t=0;t<steps;++t) {
                                #pragma omp for schedule(static)
                                for(int b=0;b<batch;++b) checksum+=step_case(cases[b],trace,weights,t);
                            }
                        }
                    } else {
                        #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:checksum)
                        for(int b=0;b<batch;++b) for(int t=0;t<steps;++t)
                            checksum+=step_case(cases[b],trace,weights,t);
                    }
                    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                    timings.push_back(seconds/steps);
                }
                std::sort(timings.begin(),timings.end());
                std::string row="{\"device\":\"cpu\",\"threads\":"+std::to_string(threads)+
                    ",\"batch\":"+std::to_string(batch)+",\"mode\":\""+(sync?"synchronous":"independent")+
                    "\",\"milliseconds_per_batch\":"+std::to_string(timings[1]*1000)+
                    ",\"inferences_per_second\":"+std::to_string(batch/timings[1])+
                    ",\"checksum\":"+std::to_string(checksum)+"}";
                out<<row<<'\n'<<std::flush;std::cout<<row<<'\n'<<std::flush;
            }
        }
    }
}
