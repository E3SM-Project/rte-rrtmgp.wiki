# Why rewrite in C++?

The main motivation for a rewrite in C++ is to avoid the many subtle compiler bugs present in OpenMP and OpenACC runtimes for PGI, GNU, XL, and Cray, especially given the large use of modern Fortran features in the RRTMGP code, such as type-bound procedures in classes and class references present in kernels. We've been working on the OpenACC port for several years, and still it is not well supported by PGI's OpenACC. With a C++ port, we are pretty much guaranteed the code will perform well on AMD, Intel, and Nvidia GPUs with a single source code. Also, experience has shown the number of bugs in C++ compiler implementations are significantly fewer than Fortran directives-based approaches. Finally, even with Fortran directives, it may still be necessary to have both OpenMP and OpenACC directives, which will not be ideal.

# Workflow

## Testing Framework

Luckily, the RRTMGP codebase comes with its own testing framework using clear sky and cloudy forcing data. We will use this testing framework for the vast majority of our testing. The results can be diff'd based on an envelope defined by `-O0` and `-O3` compiler optimizations as an expected bit-level difference.

There are parts of the code that will not be covered in the existing testing framework, so before moving each piece into C++, we will need to ensure that piece is covered by the test (a `printf` will suffice for this). For any piece not covered by the existing testing framework, we will need to create a unit test for that, presumably forced by random data.

Each testing cycle should also include `valgrind`, `cuda-memcheck`, Fortran bounds checking, and C++ MD Array bounds checking as well. This can be done in three total passes: (1) A `valgrind` pass on the CPU, (2) A Fortran and C++ bounds checking pass on the CPU, and (3) A `cuda-memcheck` pass on the GPU with answer checking. Given the testing framework runs in tens of seconds, this should be OK for a development cycle time length.

## Incremental Porting

The ideal workflow for an effort of this type is to change as little code as possible at a time between testing cycles. That way, when a bug is introduced, it can only be due to a very limited number of lines of code. It makes maintaining a bug-free code significantly easier. Along these lines, the plan is to port one routine at a time starting at the lowest level kernels first, and working our way up from there. 

### Workflow for Each Routine

We will use the Fortran `iso_c_binding` to call C++ routines from Fortran. For a given routine, 





