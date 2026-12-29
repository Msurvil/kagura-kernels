/* SPDX-License-Identifier: MIT */
#include "hobbit/mixed_repacker.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
void put32(std::vector<unsigned char> &out, std::uint32_t v) { for (unsigned i=0;i<4;++i) out.push_back(static_cast<unsigned char>(v>>(8*i))); }
void put64(std::vector<unsigned char> &out, std::uint64_t v) { for (unsigned i=0;i<8;++i) out.push_back(static_cast<unsigned char>(v>>(8*i))); }
void string_value(std::vector<unsigned char> &out, const std::string &v) { put64(out,v.size()); out.insert(out.end(),v.begin(),v.end()); }
void meta(std::vector<unsigned char> &out,const std::string &k,std::uint32_t v){string_value(out,k);put32(out,4);put32(out,v);}
std::filesystem::path make_file(const std::filesystem::path &path,hobbit::Topology t,std::uint32_t type,std::size_t bytes,unsigned char seed){
  struct T{std::string n;std::uint64_t o;}; std::vector<T> ts; std::uint64_t total=0;
  for(std::uint32_t l=0;l<t.num_layers;++l)for(std::uint32_t e=0;e<t.num_experts;++e)for(const char *p:{"gate","up","down"}){ts.push_back({"blk."+std::to_string(l)+".expert."+std::to_string(e)+"."+p+".weight",total});total+=bytes;}
  std::vector<unsigned char> h;put32(h,0x46554747);put32(h,3);put64(h,ts.size());put64(h,5);meta(h,"general.alignment",32);meta(h,"hobbit.num_layers",t.num_layers);meta(h,"hobbit.num_experts",t.num_experts);meta(h,"hobbit.hidden_dim",t.hidden_dim);meta(h,"hobbit.inter_dim",t.inter_dim);
  for(const auto &x:ts){string_value(h,x.n);put32(h,1);put64(h,type==0?bytes/4:bytes/2);put32(h,type);put64(h,x.o);} h.resize((h.size()+31)&~std::size_t(31));
  std::vector<unsigned char>d(static_cast<std::size_t>(total));for(std::size_t i=0;i<d.size();++i)d[i]=static_cast<unsigned char>(seed+i*13);
  auto crc=hobbit::crc32c(d.data(),d.size());std::ofstream o(path,std::ios::binary);o.write((char*)h.data(),h.size());o.write((char*)d.data(),d.size());unsigned char f[16]={'H','O','B','C','R','C','3','2',(unsigned char)crc,(unsigned char)(crc>>8),(unsigned char)(crc>>16),(unsigned char)(crc>>24),0,0,0,0};o.write((char*)f,16);return path;
}
}
int main(){
  const auto dir=std::filesystem::temp_directory_path()/"hobbit-mixed-bench";std::filesystem::create_directories(dir);
  const hobbit::Topology t{2,8,128,128};auto hi=make_file(dir/"hi.gguf",t,0,65536,7);auto lo=make_file(dir/"lo.gguf",t,1,16384,91);
  auto high=hobbit::GgufFile::open(hi),low=hobbit::GgufFile::open(lo);std::vector<hobbit::MixedPlan> plan;for(std::uint32_t l=0;l<t.num_layers;++l)plan.push_back({l,2,6,{0,1}});
  constexpr int rounds=5;auto begin=std::chrono::steady_clock::now();hobbit::DryRunStats s{};for(int i=0;i<rounds;++i)s=hobbit::dry_run(high,low,plan);auto middle=std::chrono::steady_clock::now();hobbit::write_hybrid_pack(dir/"bench.hpack",high,low,plan,{4U*1024U*1024U});auto end=std::chrono::steady_clock::now();
  const double planning_us=std::chrono::duration<double,std::micro>(middle-begin).count()/rounds;const double seconds=std::chrono::duration<double>(end-middle).count();const double mb=static_cast<double>(s.raw_payload_bytes)/(1024.0*1024.0);std::cout<<"planning_us="<<planning_us<<" streaming_MBps="<<(mb/seconds)<<" streaming_GBps="<<(mb/seconds/1024.0)<<" payload_MB="<<mb<<"\n";std::error_code e;std::filesystem::remove_all(dir,e);return 0;
}
