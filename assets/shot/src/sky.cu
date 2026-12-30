#include "common.cuh"
static float3 *frame=nullptr;static size_t capacity=0;
static Maps maps;
#include "solar.cuh"
#include "finish.cuh"
static cudaArray_t layers[3];
extern "C" int loadMap(int i,int w,int h,void* data){
    if(i<0 || i>2)return 1;
    cudaChannelFormatDesc fmt=cudaCreateChannelDesc<uchar4>();
    if(i==1){fmt=cudaCreateChannelDesc<ushort4>();fmt.f=cudaChannelFormatKindFloat;}
    if(!layers[i]){
        OK(cudaMallocArray(&layers[i],&fmt,w,h));
        cudaTextureDesc td={};td.filterMode=cudaFilterModeLinear;
        td.readMode=(i==1)?cudaReadModeElementType:cudaReadModeNormalizedFloat;
        td.normalizedCoords=1;td.addressMode[0]=i==1?cudaAddressModeWrap:cudaAddressModeClamp;
        td.addressMode[1]=cudaAddressModeClamp;
        cudaResourceDesc r={};r.resType=cudaResourceTypeArray;r.res.array.array=layers[i];
        cudaTextureObject_t tex;OK(cudaCreateTextureObject(&tex,&r,&td,nullptr));
        if(i==0){maps.sun=tex;maps.sw=w;maps.sh=h;}
        else if(i==1){maps.sky=tex;maps.mw=w;maps.mh=h;}
        else if(i==2)maps.next=tex;
    }
    int size=w*((i==1)?8:4);
    OK(cudaMemcpy2DToArray(layers[i],0,0,data,size,size,h,cudaMemcpyHostToDevice));return 0;
}
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <fstream>
#include <iterator>
#include <string>
#define RT(x) {OptixResult _r=(x); if(_r!=OPTIX_SUCCESS){fprintf(stderr,"Optix %d at %d %s\n",_r,__LINE__,optixGetErrorString(_r));return 1;}}
static void logcb(unsigned level,const char*tag,const char*msg,void*){ if(level<=2)fprintf(stderr,"%s %s\n",tag,msg);}
static OptixDeviceContext context;
static OptixPipeline pipeRT;
static Scene host, *gpu;
static OptixShaderBindingTable table;
static OptixTraversableHandle parts[16];
template<typename T> static CUdeviceptr dev(T* p){return reinterpret_cast<CUdeviceptr>(p);}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {char h[OPTIX_SBT_RECORD_HEADER_SIZE];};
extern "C" int start(){
    OK(cudaFree(nullptr));RT(optixInit());
    OptixDeviceContextOptions cfg={};cfg.logCallbackFunction=logcb;cfg.logCallbackLevel=2;
    RT(optixDeviceContextCreate(0,&cfg,&context));
    OptixModuleCompileOptions m={};
    m.optLevel=OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    m.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    OptixPipelineCompileOptions p={};
    p.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    p.numPayloadValues=3;p.numAttributeValues=2;
    p.pipelineLaunchParamsVariableName="scene";p.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    std::ifstream src("build/rays.optixir",std::ios::binary);
    std::string raw((std::istreambuf_iterator<char>(src)),std::istreambuf_iterator<char>());
    OptixModule mod=nullptr;
    RT(optixModuleCreate(context,&m,&p,raw.data(),raw.size(),nullptr,nullptr,&mod));
    OptixProgramGroupDesc d[3]={};
    d[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;d[0].raygen.module=mod;d[0].raygen.entryFunctionName="__raygen__camera";
    d[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;d[1].miss.module=mod;d[1].miss.entryFunctionName="__miss__space";
    d[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;d[2].hitgroup.moduleCH=mod;d[2].hitgroup.entryFunctionNameCH="__closesthit__hull";
    OptixProgramGroup g[3]={};OptixProgramGroupOptions o={};
    RT(optixProgramGroupCreate(context,d,3,&o,nullptr,nullptr,g));
    OptixPipelineLinkOptions l={};l.maxTraceDepth=1;
    RT(optixPipelineCreate(context,&p,&l,g,3,nullptr,nullptr,&pipeRT));
    Record records[3]={},*r;
    OptixStackSizes stack={};
    for(int k=0;k<3;k++){
        RT(optixSbtRecordPackHeader(g[k],&records[k]));
        RT(optixUtilAccumulateStackSizes(g[k],&stack,pipeRT));
    }
    unsigned tr,st,co;
    RT(optixUtilComputeStackSizes(&stack,1,0,0,&tr,&st,&co));
    RT(optixPipelineSetStackSize(pipeRT,tr,st,co,2));
    OK(cudaMalloc(&r,sizeof(records)));OK(cudaMemcpy(r,records,sizeof(records),cudaMemcpyHostToDevice));
    table.raygenRecord=dev(r);
    table.missRecordBase=dev(r+1);table.missRecordCount=1;table.missRecordStrideInBytes=sizeof(Record);
    table.hitgroupRecordBase=dev(r+2);table.hitgroupRecordCount=1;table.hitgroupRecordStrideInBytes=sizeof(Record);
    OK(cudaMalloc(&gpu,sizeof(Scene)));
    return 0;
}
static void *scratch,*ias;static size_t scSize,iasSize;
static int build(OptixBuildInput &b,OptixTraversableHandle &handle,bool top){
    OptixAccelBuildOptions ops={};
    ops.buildFlags=top?OPTIX_BUILD_FLAG_PREFER_FAST_BUILD:OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    ops.operation=OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes={};
    RT(optixAccelComputeMemoryUsage(context,&ops,&b,1,&sizes));
    if(sizes.tempSizeInBytes>scSize){
        if(scratch) OK(cudaFree(scratch));
        scSize=sizes.tempSizeInBytes;OK(cudaMalloc(&scratch,scSize));
    }
    void *mem=ias;
    if(!top||iasSize<sizes.outputSizeInBytes){
        OK(cudaMalloc(&mem,sizes.outputSizeInBytes));
        if(top){if(ias)OK(cudaFree(ias));ias=mem;iasSize=sizes.outputSizeInBytes;}
    }
    RT(optixAccelBuild(context,0,&ops,&b,1,dev(scratch),scSize,dev(mem),sizes.outputSizeInBytes,&handle,nullptr,0));
    return 0;
}
extern "C" int model(int k,int count,float4* vertices){
    if(k>=16||count<3||count%3)return 1;
    OK(cudaMalloc(&host.shape[k],count*sizeof(float4)));
    OK(cudaMemcpy(host.shape[k],vertices,count*sizeof(float4),cudaMemcpyHostToDevice));
    CUdeviceptr v=dev(host.shape[k]);
    unsigned flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixBuildInput b={};b.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    auto& a=b.triangleArray;a.vertexBuffers=&v;a.numVertices=count;
    a.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;a.vertexStrideInBytes=16;
    a.flags=&flags;a.numSbtRecords=1;
    return build(b,parts[k],false);
}
extern "C" int assembly(int count,Body* mat,int n,Cone* jet){
    static OptixInstance* devs;
    static std::vector<OptixInstance> objs;
    if(n>64)return 1;
    host.cones=n;memcpy(host.jet,jet,n*sizeof(Cone));
    if(!devs){
        objs.resize(count);
        OK(cudaMalloc(&devs,count*sizeof(OptixInstance)));
        OK(cudaMalloc(&host.bodies,count*sizeof(Body)));
    }
    if(count!=objs.size())return 1;
    for(int i=0;i<count;i++){
        auto& a=objs[i];
        memcpy(a.transform,mat+i,48);
        a.instanceId=i;a.visibilityMask=255;
        a.traversableHandle=parts[(int)mat[i].info.x];
    }
    OK(cudaMemcpy(host.bodies,mat,count*sizeof(Body),cudaMemcpyHostToDevice));
    OK(cudaMemcpy(devs,objs.data(),count*sizeof(OptixInstance),cudaMemcpyHostToDevice));
    OptixBuildInput b={}; b.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    b.instanceArray.instances=dev(devs);b.instanceArray.numInstances=count;
    return build(b,host.top,true);
}
extern "C" int paint(float *cam,int w,int h,int k,int n,float dx,float dy){
    size_t bytes=w*h*sizeof(float3);
    if(capacity<bytes){if(frame)cudaFree(frame);OK(cudaMalloc(&frame,bytes));capacity=bytes;}
    sunlight(w,h);host.stellar=solarBuffer;host.direct=directBuffer;host.pixels=frame;host.atlas=maps;host.c=*(Shot*)cam;host.w=w;host.h=h;host.first=k==0;
    host.weight=1.f/n;host.dx=dx;host.dy=dy;
    OK(cudaMemcpyAsync(gpu,&host,sizeof(Scene),cudaMemcpyHostToDevice));
    RT(optixLaunch(pipeRT,0,dev(gpu),sizeof(Scene),&table,w,h,1));
    return 0;
}
