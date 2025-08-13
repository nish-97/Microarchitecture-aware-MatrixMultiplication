    • Optimization using blocking :-

        1. Performance Gain:-
		Blocking the matrices reduces the cache misses since both blocks can be stored in L1 cache and thus only the first access of an element will result in cache miss and all other access will be a cache hit. 
	 The performance gain for different matrix sizes are as follows:


| Input size/Dimension of matrix | Speedup |
|--------------------------------|---------|
| 100                            | 1.28    |
| 200                            | 1.45    | 
| 800                            | 2.03    |  


2. Choosing optimum block size:-

    • L1 Cache size :- 64KB (2 instances)
    • Size of double :- 8bytes
      
      To  get ideal block size:
		Size of cache>=3*(Size of blocked matrix)  
// cache should accommodate 3 blocked matrices.

So, 32Kbytes >=3*(B^2)*8bytes
where, B is dimension of blocked matrix .
		B>=36

CONSTRAINT :- Block size should be a factor of dimension of matrix.
So for a matrix of dimension 100.

Keeping this in mind the optimum block size is :
		B=20                          


    • Optimization using Prefetching:


1. Performance Gain:-
	Prefetching elements of matrices before it’s required improves the performance.


| Input size/Dimension of matrix | Speedup |
|--------------------------------|---------|
| 100                            | 1.43    |
| 200                            | 1.54    | 
| 800                            | 2.31    |

	
2. Choosing where to prefetch:-

	Cache line size :- 64B
	Size of double :-8B

Thus on a  miss 8 doubles are brought into cache so, we are prefetching every 8th  
element of both the matrix. 

    • Optimization using SIMD:-

1. 	Performance Gain:-

	In this section we have used SIMD (Single Instruction Multipe Data) type instructions to optimize matrix multiplication performance.
SIMD instructions are used to operate on multiple data values with the help of a single instruction, thereby parallelizing the multiple operations multifold with the help of a single machine level instruction.

	

| Input size/Dimension of matrix | Speedup |
|--------------------------------|---------|
| 100                            | 2.95    |
| 200                            | 2.78    | 
| 800                            | 2.87    |

2.	Implementation :-
	n this task, we have used AVX(Advanced Vector Instructions) instruction set available in the x86 architecture which uses multiple 256 bit registers (YMM registers).

As our matrix has double values (8B), so we can accommodate 4 doubles in one YMM register of 256 bits and then operate on them in one go. We store 4 doubles from matrix A, four doubles from matrix B, and four doubles from matrix C and then apply matrix multiplication logic on them to get the desired resultant matrix. While operating on SIMD instructions, we make use of AVX intrinsics functions like - 

_mm256_loadu_pd(double *d)– Loads four doubles into a 256 bit register starting from a double address (The memory need not be aligned)

_mm256_set1_pd(double d) - Sets a double value into a 256 bit register, copying it in all positions

mm256_mul_pd(m256d,_m256d) – Multiplies two vectors(_m256d datatype) i.e. 4 doubles in a single instruction parallely

mm256_add_pd(m256d,_m256d) – Adds two vectors(_m256d datatype) i.e. 4 doubles in a single instruction parallely

_mm256_storeu_pd(double *d) - Stores four doubles into a 256 bit register starting from a double address (The memory need not be aligned)

Steps involved - 

STEP 1
As an enhancement over normal matrix multiplication, in matrix multiplication using      SIMD, we fetch sixteen doubles of four consecutive rows of matrix B at a time in four different vectors. (Vector X’s)

STEP 2
We fetch four doubles of a single row from matrix A in single vector. (Vector Y)

STEP 3
We multiply each element of vector Y with a complete vector X, thereby giving the corresponding intermediate resultant vector in matrix C. (Vector Z)

STEP 4
We repeat the above steps in a loop iterating over matrix A,B and C, storing appropriate doubles in a vector and then multiplying the vectors followed by adding into the vector which corresponds to the resultant matrix elements.

Execution Time -

We reported a normalized performance gain of 2.6~2.9 over baseline normal matrix multiplication, for varying matrix dimensions which shows the enhanced performance gain over baseline version.


Limitations & Trade-offs :

	One of the limitations faced by the SIMD implementation is that since we can store 4 doubles in one go in a single vector, we need the matrix dimension to be a multiple of 4. On giving a matrix size of a non multiple of 4, the stray values may lead to a Segmentation fault.
Secondly, there are only a limited number of YMM (256 bit) registers present in the x86 architecture, thus there will always be a competition by the double values to get a register allocated to them, which may lead to a slight increase in execution time.
Thirdly, there is a difference in execution time based on the way the SIMD multiplication is implemented in the code, using vectors to store particular values and computing on them in one iteration, which is better than frequently swapping values in the vectors, which  adds to the execution time.


   

    • Optimization using Blocking+SIMD:


1. Performance Gain:-

	In this idea we have used the combination of all three techniques namely – Blocking, SIMD and Prefetching to further optimise the matrix multiplication. Exploiting the performance gain achieved by each of the individual techniques, we have used SIMD instructions’ utility on blocked matrices and also prefetched data into the cache which will be used in the subsequent iterations of the implementation. This makes the best use of all the three techniques and reports a significant performance gain over each of individual techniques’ implementation or a combination of any two of them.



| Input size/Dimension of matrix | Speedup |
|--------------------------------|---------|
| 100                            | 2.97    |
| 200                            | 3.05    | 
| 800                            | 4.28    |



    • Optimization using Prefetching+SIMD:



1. Performance Gain:-

	In this section, we have used the combination of prefetching and SIMD to further optimize the performance of matrix multiplication. As we already understood from the prefetching idea that we can use compiler provided functions to prefetch data into the cache, which will be used in near future by the processor. Using this idea in the SIMD implementation, we can prefetch data in the cache which will be accessed in the subsequent iterations of the SIMD implementation i.e. prefetch data that will be used as vectors for computation in the SIMD implementation.



| Input size/Dimension of matrix | Speedup |
|--------------------------------|---------|
| 100                            | 2.91    |
| 200                            | 2.83    | 
| 800                            | 3.00    |



    • Optimization using Blocking+Prefetching:



1. Performance Gain:-

	In this section, we have used the combination of prefetching and blocking to further optimize the performance of matrix multiplication. As we already understood from the prefetching idea that we can use compiler provided functions to prefetch data into the cache, which will be used in near future by the processor. Using this idea in the blocking implementation, we can prefetch data of blocked matrix in the cache which will be accessed in the subsequent iterations.



| Input size/Dimension of matrix | Speedup |
|--------------------------------|---------|
| 100                            | 1.28    |
| 200                            | 1.45    | 
| 800                            | 2.03    |




    • Optimization using Blocking+SIMD+Prefetching:



1. Performance Gain:-
	In this idea we have used the combination of all three techniques namely – Blocking, SIMD and Prefetching to further optimize the matrix multiplication. Exploiting the performance gain achieved by each of the individual techniques, we have used SIMD instructions’ utility on blocked matrices and also prefetched data into the cache which will be used in the subsequent iterations of the implementation. This makes the best use of all the three techniques and reports a significant performance gain over each of individual techniques’ implementation or a combination of any two of them.



| Input size/Dimension of matrix | Speedup |
|--------------------------------|---------|
| 100                            | 2.86    |
| 200                            | 3.02    | 
| 800                            | 4.28    |


• Plot And Figures:


![Graph:Speedup at different input size](https://drive.google.com/uc?export=view&id=1CZConhOTVB4JZa3TAQ2ji5W0tJCaeq1n)
![Graph:Speedup at different input size](https://drive.google.com/uc?export=view&id=1B3BCNBDObTwXjcn9-6XSozoRpJoJjV4H)


