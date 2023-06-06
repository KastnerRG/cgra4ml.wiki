<a name="innovation"></a> While there are several hardware accelerators available, they are either tailored for particular neural networks or have their own difficult-to-use workflows. We integrate our design into HLS4ML, hence solving a major problem in a tool widely being used in the scientific community. In addition, our architecture has the following features:

### 1. Uniform dataflow
Conv2d, Dense, and Matmul layers are all executed through similar dataflow, with 100% PE utilization

### 2. AXI Stream Design
Each module is built with AXI Stream interfaces, therefore can be easily implemented into various SoC architectures

### 3. Distributed controller
A header of a few configuration bits is sent along the datapath itself, which is received at various stages of the pipelined design to reconfigure those stages locally, on-the-fly within one clock. This eliminates the need to flush the entire pipeline to process a different layer or a new DNN with a different size. PEs dynamically regroup to process different kernel sizes optimally.

### 4. PE-Design
A processing element here consists of only a multiplier, adder and pipeline registers. Partial sums are kept only inside accumulators through the entire processing, to produce an output pixel. No SRAMs are needed to store partial sums.