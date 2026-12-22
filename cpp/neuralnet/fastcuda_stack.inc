// Included in fastcuda_kernels.cu, in namespace fc. Only the transformer
// stack is replaced. The ordinary CUDA model owns the stem, tip, heads,
// graph capture and scratch lifetime.
namespace {
struct StackScratch;
using RunStack = void (*)(const Stack&, int, half*, bool, StackScratch&, cudaStream_t);
}

struct Stack {
  RunStack run;
  StackPlan plan;
  SharedDeviceWeights weights;
};

namespace {
constexpr int BoardArea = 361;
constexpr size_t MaskedBytes = 2 * 384 * 32 * sizeof(half) + 12 * sizeof(uint32_t);

__global__ void compactMask19(const half* mask, uint8_t* perRow, uint32_t* words) {
  const int i = threadIdx.x;
  const int row = blockIdx.x * BoardArea + i;
  const bool valid = i < BoardArea && __half2float(mask[row]) > 0.5f;
  if(i < BoardArea)
    perRow[row] = valid;
  const unsigned bits = __ballot_sync(0xffffffff, valid);
  if((i & 31) == 0)
    words[blockIdx.x * 12 + (i >> 5)] = bits;
}

// Each tile loader may read the padding on its last CTA. Reserve whole
// tiles, including for non-power-of-two batches. QKV is dead by the time
// the FFN intermediate is produced, so both use the same scratch region.
struct StackScratch {
  const int rows;
  const int padded;
  half* inner;
  int8_t* quant;
  half* qkv;
  float* rowScale;
  float* groupScale;
  uint8_t* mask;
  uint32_t* bits;
  size_t bytes = 0;

  StackScratch(const StackPlan& plan, int batch, void* workspace) :
    rows(batch * BoardArea), padded(((rows + 127) / 128 + 1) * 128) {
    auto take = [&](size_t len) {
      auto ptr = workspace ? static_cast<uint8_t*>(workspace) + bytes : nullptr;
      bytes += (len + 255) & ~size_t(255);
      return ptr;
    };
    const size_t elements = size_t(padded) * plan.channels;
    inner = plan.nested ? reinterpret_cast<half*>(take(2 * elements)) : nullptr;
    quant = reinterpret_cast<int8_t*>(take(2 * elements));
    qkv = reinterpret_cast<half*>(take(std::max(6 * elements, size_t(padded) * plan.ffn)));
    rowScale = reinterpret_cast<float*>(take(sizeof(float) * padded));
    groupScale = reinterpret_cast<float*>(take(sizeof(float) * padded * std::max(plan.channels / 32, plan.ffn / 64)));
    mask = take(padded);
    bits = reinterpret_cast<uint32_t*>(take(sizeof(uint32_t) * batch * 12));
  }
};

template<bool Masked, int Mode>
void attention(const StackPlan& p, int batch, const DeviceInnerLayer* layer, StackScratch* buf, cudaStream_t stream) {
  // A single grid serves every head count, with D=32. For narrow widths the
  // QKV epilogue has already applied RoPE. Other widths rotate on load.
  constexpr int warps = 12;
  auto run = [&](auto kernel, int splits) {
    if(!layer) {
      if constexpr (Masked)
        FC_CHECK_CUDA(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(MaskedBytes)));
      return;
    }
    kernel<<<dim3(splits,p.channels/32,batch),warps * 32,Masked ? MaskedBytes : 0,stream>>>(
      buf->qkv,layer->rope_cos_sin,buf->bits,buf->quant,buf->groupScale,buf->padded);
  };
  if constexpr (Mode == 2) {
    if(p.channels % 128 != 0)
      return run(megaFusedAttn19Fp16Grp32Kernel<Masked,2,warps,2,96,1,Mode,0,true>,2);
    if(p.sm >= 120)
      return run(megaFusedAttn19Fp16Grp32Kernel<Masked,1,warps,2,96,0,Mode,0>,1);
  }
  run(megaFusedAttn19Fp16Grp32Kernel<Masked,2,warps,2,96,1,Mode,0>,2);
}

template<int Mode>
void attention(const StackPlan& p, bool masked, int batch, const DeviceInnerLayer& l, StackScratch& b, cudaStream_t s) {
  if(masked) attention<true,Mode>(p,batch,&l,&b,s);
  else attention<false,Mode>(p,batch,&l,&b,s);
}

// Derive the launch and the kernel's warp layout from the same tile.
// One warp covers 32 rows. In particular, a 128x96 tile with 32 columns
// per warp needs 12 warps, even at a batch size of one.
template<int M, int N, int WarpN>
struct Tile {
  static_assert(M % 32 == 0 && N % WarpN == 0);
  static constexpr int wm = M/32;
  static constexpr int wn = N/WarpN;
  static constexpr int threads = wm * wn * 32;

  template<int Width>
  static dim3 grid(int rows) {
    static_assert(Width % N == 0);
    return dim3((rows + M - 1)/M,Width/N);
  }
};

template<int K, int N, bool Residual, int BM, int BN, int WN, int Stages,
         bool Swizzle = true, bool Prefetch = true, bool Fp8 = false, bool Rotate = false, int MinBlocks = 2>
void project(int rows, const int8_t* x, const float* scales, const int8_t* w, const float* ws,
             half* y, cudaStream_t s, const half2* rope = nullptr) {
  using T = Tile<BM,BN,WN>;
  fusedInt8GemmTileKernel<K,N,Residual,BM,BN,T::wm,T::wn,Swizzle,MinBlocks,Stages,true,Prefetch,Fp8,Rotate>
    <<<T::template grid<N>(rows),T::threads,0,s>>>(x,scales,w,ws,y,rows,rope);
}

template<int K, int N, bool Residual>
void projectWide(int sm, int rows, const int8_t* x, const float* scales, const int8_t* w, const float* ws,
                 half* y, cudaStream_t s) {
  if(sm == 89)
    project<K,N,Residual,128,128,64,3>(rows,x,scales,w,ws,y,s);
  else
    project<K,N,Residual,128,128,64,2>(rows,x,scales,w,ws,y,s);
}

template<int C>
void qkv(const StackPlan& p, const DeviceInnerLayer& l, StackScratch& b, cudaStream_t s) {
  if constexpr (C % 128 != 0) {
    if(p.sm == 86)
      project<C,3*C,false,96,96,32,2,true,false,false,true,3>(
        b.rows,b.quant,b.rowScale,l.w_qkv,l.s_qkv,b.qkv,s,l.rope_cos_sin);
    else
      project<C,3*C,false,128,96,32,3,true,false,false,true>(
        b.rows,b.quant,b.rowScale,l.w_qkv,l.s_qkv,b.qkv,s,l.rope_cos_sin);
  }
  else
    projectWide<C,3*C,false>(p.sm,b.rows,b.quant,b.rowScale,l.w_qkv,l.s_qkv,b.qkv,s);
}

template<int C>
void affineQuant(const half* x, const float* scale, const float* bias, int act, bool masked, StackScratch& b, cudaStream_t s) {
  const int grid = b.padded / 8;
  if(masked)
    scaleBiasActInt8WarpKernel<C,true><<<grid,256,0,s>>>(x,b.mask,scale,bias,b.quant,b.rowScale,b.rows,b.padded,act);
  else
    scaleBiasActInt8WarpKernel<C,false><<<grid,256,0,s>>>(x,nullptr,scale,bias,b.quant,b.rowScale,b.rows,b.padded,act);
}

template<int C, int F, int BN, int WN, int Unroll = 1>
void groupDown(const DeviceInnerLayer& l, half* x, StackScratch& b, cudaStream_t s) {
  using T = Tile<128,BN,WN>;
  gemmDnGrp64Kernel<F,C,128,BN,T::wm,T::wn,2,2,Unroll,true>
    <<<T::template grid<C>(b.rows),T::threads,0,s>>>(
      reinterpret_cast<int8_t*>(b.qkv),b.groupScale,l.w_down,l.s_down,x,b.rows,b.padded);
}

template<int C, int F>
void groupFfn(const StackPlan& p, const DeviceInnerLayer& l, half* x, StackScratch& b, cudaStream_t s) {
  using T = Tile<128,64,32>;
  auto up = [&](auto kernel) {
    kernel<<<T::grid<F>(b.rows),T::threads,0,s>>>(
      b.quant,b.rowScale,l.w_ug,l.s_ug,reinterpret_cast<int8_t*>(b.qkv),b.groupScale,b.rows,b.padded,C);
  };
  if((p.sm == 89 && C != 192) || (p.sm >= 120 && C >= 256))
    up(dualFfnWmGrp64Int8Kernel<C,F,128,T::wm,2,3,true>);
  else
    up(dualFfnWmGrp64Int8Kernel<C,F,128,T::wm,2,2,true>);

  if constexpr (C == 96)
    groupDown<C,F,96,32>(l,x,b,s);
  else if constexpr (C % 64 != 0)
    groupDown<C,F,32,32>(l,x,b,s);
  else if constexpr (C == 192) {
    if(p.sm == 89)
      groupDown<C,F,96,32>(l,x,b,s);
    else
      groupDown<C,F,64,32>(l,x,b,s);
  }
  else if constexpr (C % 128 != 0)
    groupDown<C,F,64,32>(l,x,b,s);
  else if(p.sm >= 120 || (C == 128 && p.sm == 86))
    groupDown<C,F,64,32>(l,x,b,s);
  else
    groupDown<C,F,128,64,(C == 256 || C == 512) ? 4 : 1>(l,x,b,s);
}

template<int C, int F>
void fp8DownFfn(const StackPlan& p, const DeviceInnerLayer& l, half* x, StackScratch& b, cudaStream_t s) {
  using T = Tile<128,64,32>;
  auto up = [&](auto kernel) {
    kernel<<<T::grid<F>(b.rows),T::threads,0,s>>>(b.quant,b.rowScale,l.w_ug,l.s_ug,b.qkv,nullptr,b.rows,b.padded);
  };
  if(p.sm == 89)
    up(dualFfnWm64OutKernel<C,F,128,T::wm,3,2,3>);
  else
    up(dualFfnWm64OutKernel<C,F,128,T::wm,2,2,3>);

  auto mid = reinterpret_cast<int8_t*>(b.qkv);
  if constexpr (C == 192)
    project<F,C,true,128,64,32,2,true,true,true,false,3>(b.rows,mid,nullptr,l.w_down,l.s_down,x,s);
  else if(p.sm == 89)
    project<F,C,true,128,128,64,2,true,false,true>(b.rows,mid,nullptr,l.w_down,l.s_down,x,s);
  else
    project<F,C,true,128,128,64,2,true,true,true>(b.rows,mid,nullptr,l.w_down,l.s_down,x,s);
}

template<int C, int F>
void runStack(const Stack& stack, int batch, half* trunk, bool masked, StackScratch& b, cudaStream_t s) {
  const auto& p = stack.plan;
  half* x = p.nested ? b.inner : trunk;
  // A three-stage pipeline preloads two 64-channel tiles, the last of
  // which can be partial. FFN outputs use full 64-channel groups.
  static_assert(C >= 96 && C % 32 == 0 && F % 64 == 0);
  constexpr bool dedicatedWidth = C == 192 || C == 256;
  auto rms = [&](const half* gamma, float eps) {
    constexpr int lanes = C % 64 != 0 ? 8 : C % 128 != 0 ? 16 : 32;
    auto launch = [&](auto kernel) {
      kernel<<<b.padded/8,8*lanes,0,s>>>(x,gamma,b.quant,b.rowScale,b.rows,b.padded,eps);
    };
    if(p.usesHadamard())
      launch(rmsnorm8BitWarpKernel<C,false,lanes,true>);
    else
      launch(rmsnorm8BitWarpKernel<C,false,lanes>);
  };
  for(const auto& outer : stack.weights.blocks) {
    if constexpr (dedicatedWidth) {
      if(p.nested) {
        affineQuant<2*C>(trunk,outer.pre_scale,outer.pre_bias,outer.pre_act,masked,b,s);
        if constexpr (C == 192)
          project<2*C,C,false,128,96,32,3,true,false>(b.rows,b.quant,b.rowScale,outer.w_pre_i8,outer.s_pre_i8,x,s);
        else
          project<2*C,C,false,128,128,64,2>(b.rows,b.quant,b.rowScale,outer.w_pre_i8,outer.s_pre_i8,x,s);
      }
    }

    for(const auto& l : outer.inner) {
      rms(l.norm1_gamma,l.norm1_eps);
      qkv<C>(p,l,b,s);
      if(C == 256 && l.staticOut) {
        attention<4>(p,masked,batch,l,b,s);
        if constexpr (C == 256)
          project<C,C,true,128,128,64,2,false,false>(b.rows,b.quant,nullptr,l.w_out,l.s_out,x,s);
      }
      else {
        attention<2>(p,masked,batch,l,b,s);
        constexpr int bn = C == 96 ? 96 : C % 64 == 0 ? 64 : 32;
        using T = Tile<128,bn,32>;
        gemmOutGrp32Kernel<C,C,128,bn,T::wm,T::wn,2,2,1,true><<<T::template grid<C>(b.rows),T::threads,0,s>>>(
          b.quant,b.groupScale,l.w_out,l.s_out,x,b.rows,b.padded);
      }

      rms(l.norm2_gamma,l.norm2_eps);
      if constexpr (dedicatedWidth) {
        if(l.fp8Down) {
          fp8DownFfn<C,F>(p,l,x,b,s);
          continue;
        }
      }
      groupFfn<C,F>(p,l,x,b,s);
    }

    if constexpr (dedicatedWidth) {
      if(p.nested) {
        affineQuant<C>(x,outer.post_scale,outer.post_bias,outer.post_act,masked,b,s);
        projectWide<C,2*C,true>(p.sm,b.rows,b.quant,b.rowScale,outer.w_post_i8,outer.s_post_i8,trunk,s);
      }
    }
  }
}

// A table miss need not cost an entire native attention and FFN pair.
// Keep the original C stride (a whole number of heads), and round only
// the FFN hidden dimension up to a tile, with zero weights on both sides.
int variableFfnWidth(int c, int f) {
  if(c < 96 || c > 1024 || c % 32 != 0 || f < 128 || f > 8192)
    return 0;
  return ((f + 63) / 64) * 64;
}

template<int Limit, bool Rotate = true>
__global__ void __launch_bounds__(256,4)
variableRms(const half* input, const half* gamma, int8_t* output, float* scales,
            int rows, int channels, float eps) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  rmsnorm8BitRow<Limit,false,32,Rotate,true>(
    input + (size_t)row*channels,gamma,output,scales,row,rows,eps,channels);
}

template<int BN>
void variableOut(const DeviceInnerLayer& l, const StackPlan& p, half* x, StackScratch& b, cudaStream_t s) {
  using T = Tile<128,BN,32>;
  const dim3 grid((b.rows+127)/128,p.channels/BN);
  gemmOutGrp32Kernel<0,0,128,BN,T::wm,T::wn,2,2,1,true><<<grid,T::threads,0,s>>>(
    b.quant,b.groupScale,l.w_out,l.s_out,x,b.rows,b.padded,p.channels);
}

template<int BN>
void variableDown(const DeviceInnerLayer& l, const StackPlan& p, half* x, StackScratch& b, cudaStream_t s) {
  using T = Tile<128,BN,32>;
  const dim3 grid((b.rows+127)/128,p.channels/BN);
  gemmDnGrp64Kernel<0,0,128,BN,T::wm,T::wn,2,2,1,true><<<grid,T::threads,0,s>>>(
    reinterpret_cast<int8_t*>(b.qkv),b.groupScale,l.w_down,l.s_down,x,b.rows,b.padded,p.ffn);
}

void runVariable(const Stack& stack, int batch, half* x, bool masked, StackScratch& b, cudaStream_t s) {
  const auto& p = stack.plan;
  // Runs inside a single native block list. The grid always covers
  // whole 32-column heads, while the hidden projection uses 64 columns.
  const int c = p.channels;
  const int tiles = (b.rows+127)/128;
  auto norm = [&](const half* gamma, float eps) {
    auto launch = [&](auto kernel) {
      kernel<<<b.padded/8,256,0,s>>>(x,gamma,b.quant,b.rowScale,b.rows,c,eps);
    };
    if(!p.usesHadamard()) launch(variableRms<256,false>);
    else if(c <= 256) launch(variableRms<256>);
    else if(c <= 384) launch(variableRms<384>);
    else if(c <= 512) launch(variableRms<512>);
    else if(c <= 768) launch(variableRms<768>);
    else launch(variableRms<1024>);
  };
  for(const auto& l : stack.weights.blocks[0].inner) {
    norm(l.norm1_gamma,l.norm1_eps);
    auto qkvLaunch = [&](auto kernel) {
      kernel<<<dim3(tiles,c/32),384,0,s>>>(
        b.quant,b.rowScale,l.w_qkv,l.s_qkv,b.qkv,b.rows,l.rope_cos_sin,c);
    };
    if(c % 128)
      qkvLaunch(fusedInt8GemmTileKernel<0,0,false,128,96,4,3,true,2,3,true,false,false,true>);
    else
      qkvLaunch(fusedInt8GemmTileKernel<0,0,false,128,96,4,3,true,2,3,true,false,false,false>);
    attention<2>(p,masked,batch,l,b,s);
    if(c % 64)
      variableOut<32>(l,p,x,b,s);
    else
      variableOut<64>(l,p,x,b,s);
    norm(l.norm2_gamma,l.norm2_eps);
    dualFfnWmGrp64Int8Kernel<0,0,128,4,2,2,true><<<dim3(tiles,p.ffn/64),256,0,s>>>(
      b.quant,b.rowScale,l.w_ug,l.s_ug,reinterpret_cast<int8_t*>(b.qkv),b.groupScale,b.rows,b.padded,c);
    if(c % 64)
      variableDown<32>(l,p,x,b,s);
    else
      variableDown<64>(l,p,x,b,s);
  }
}

// List smaller FFNs first so pruned models use the closest fixed tile.
// If more than 3/8 of that tile would be empty, try the variable-width
// implementation instead of doing the extra work.
struct StackKernel {
  int channels;
  int ffn;
  RunStack run;
};

template<int C, int F>
constexpr StackKernel entry() { return {C,F,runStack<C,F>}; }

const StackKernel* findStack(int channels, int ffn) {
  static const StackKernel kernels[] = {
    entry<96,256>(), entry<96,320>(), entry<128,384>(), entry<160,448>(),
    entry<192,512>(), entry<192,576>(), entry<224,640>(), entry<256,768>(),
    entry<320,896>(), entry<320,960>(), entry<384,1024>(), entry<384,1152>(),
    entry<448,1280>(), entry<512,1536>(), entry<640,1920>(), entry<768,2304>(),
  };
  for(const auto& k : kernels)
    if(k.channels == channels && ffn <= k.ffn && 8LL * ffn >= 5 * k.ffn)
      return &k;
  return nullptr;
}
} // namespace

// Native V16 attention. Q and K already carry the RoPE transform.
// Keep the projections, values, attention result and residual in FP16.
void evaluateV16(
  const void* q, const void* k, const void* v, const void* mask, void* out,
  int batch, int qHeads, int kvHeads, int qStride, int kStride, int vStride, cudaStream_t stream
) {
  const NativeQkv input{
    static_cast<const half*>(q), static_cast<const half*>(k), static_cast<const half*>(v),
    static_cast<const half*>(mask), qHeads / kvHeads, qStride, kStride, vStride};
  const dim3 grid(1,qHeads,batch);
  constexpr int warps = 12;
  auto launch = [&](auto kernel) {
    kernel<<<grid,warps*32,0,stream>>>(input,nullptr,nullptr,out,nullptr,0);
  };
  if(mask)
    launch(megaFusedAttn19Fp16Grp32Kernel<true,1,warps,2,96,0,1,0,true,true>);
  else
    launch(megaFusedAttn19Fp16Grp32Kernel<false,1,warps,2,96,0,1,0,true,true>);
}

bool usesVariableStack(const Stack& stack) {
  return stack.run == runVariable;
}

int stackFfnWidth(int channels, int ffn) {
  const auto* k = findStack(channels,ffn);
  return k ? k->ffn : variableFfnWidth(channels,ffn);
}

bool supportsE4M3() {
  int enabled = 0;
#if CUDART_VERSION >= 12080
  FC_CHECK_CUDA(cudaMemcpyFromSymbol(&enabled,compiledWithE4M3,sizeof(enabled)));
#endif
  return enabled != 0;
}

std::shared_ptr<Stack> uploadStack(
  const StackPlan& plan, const std::vector<HostOuterBlockDesc>& blocks, cudaStream_t stream
) {
  auto stack = std::make_shared<Stack>();
  stack->plan = plan;
  const auto* k = findStack(plan.channels,plan.ffn);
  if(k && k->ffn == plan.ffn)
    stack->run = k->run;
  else if(!plan.nested && plan.ffn > 0 && plan.ffn == variableFfnWidth(plan.channels,plan.ffn))
    stack->run = runVariable;
  else
    throw std::logic_error("Unexpected FastCUDA stack width");
  FC_CHECK_CUDA(cudaGetDevice(&stack->weights.gpuIdx));
  uploadBlocks(&stack->weights,blocks,plan.channels,plan.ffn,plan.policy,false,false,stream);
  // Set dynamic shared-memory attributes before graph capture.
  attention<true,2>(plan,0,nullptr,nullptr,stream);
  if(plan.policy.staticOut)
    attention<true,4>(plan,0,nullptr,nullptr,stream);
  return stack;
}

size_t workspaceBytes(const Stack& stack, int batch) {
  return StackScratch(stack.plan,batch,nullptr).bytes;
}

void evaluateStack(
  const Stack& stack, cudaStream_t stream, int batch, void* trunk, const void* mask, void* workspace
) {
  StackScratch buf(stack.plan,batch,workspace);
  if(mask)
    compactMask19<<<batch,384,0,stream>>>(static_cast<const half*>(mask),buf.mask,buf.bits);
  stack.run(stack,batch,static_cast<half*>(trunk),mask != nullptr,buf,stream);
}
