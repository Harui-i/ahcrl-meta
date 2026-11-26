#include "nnue_prototype.hpp"

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    auto trace=load(argv[1],2048);
    Weights weights;
    double a=run(trace,weights,1,1,0,false),b=run(trace,weights,1,1,2,true);
    if(a!=b) throw std::runtime_error("full/incremental predictions differ");
    const char* names[]={"all_groups_full", "cached_groups_full_accumulator", "cached_groups_incremental"};
    for(int batch:{1,150}) for(int mode=0;mode<3;++mode) {
        std::vector<double> samples;
        double checksum=0;
        for(int r=0;r<3;++r) {
            auto start=std::chrono::steady_clock::now();
            checksum+=run(trace,weights,batch,1,mode,false);
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            samples.push_back(ms/trace.events.size());
        }
        std::sort(samples.begin(),samples.end());
        std::cout<<"{\"name\":\""<<names[mode]<<"\",\"batch\":"<<batch
                 <<",\"median_ms_per_batch\":"<<samples[1]<<",\"microseconds_per_case\":"
                 <<samples[1]*1000/batch<<",\"checksum\":"<<checksum
                 <<",\"samples\":"<<trace.events.size()<<"}\n"<<std::flush;
    }
}
