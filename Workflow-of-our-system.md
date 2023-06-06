<a name="workflow"></a> 1. One or more Qkeras models are first converted into an intermediate representation: a chain of Bundles. Each bundle is a group of layers such as Conv2D/Dense, Maxpool, Activation, Quantization, and Residual Add.

2. The number of ROWS & COLS of processing elements can be freely chosen to fit a given FPGA or to meet certain area of silicon.

3. The bundles are analyzed, and a set of synthesis parameters are generated. These are saved as .svh, .tcl, and .h headers. Controller code (C / Python) is generated for each model

4. The project is synthesized, placed, and routed using given TCL scripts for those synthesis parameters using Cadence tools (ASIC) or Xilinx Vivado (FPGA)

5. Randomized Verification: Our test suite generates random inputs, builds test vectors, and invokes a simulator: xsim, Icarus Verilog or Xcelium, randomly toggling bus signals to ensure correct behavior. The output vector is compared with the expected vector.

6. Gale level verification is done using same test suit

7. Realization (ASIC tape out steps or FPGA programming steps)

8. Controller code is programmed into the chip and tested