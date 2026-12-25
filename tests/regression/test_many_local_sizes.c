// Copyright (c) 2026 PoCL developers
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

/*
  Launches a kernel with many different local sizes. PoCL uses the generic
  work-group function if there are too many specialized ones already.
*/

#include "pocl_opencl.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK_ERROR(err)                                                       \
  do {                                                                         \
    if ((err) != CL_SUCCESS) {                                                 \
      fprintf(stderr, "OpenCL error %d at %s:%d\n", (err), __FILE__,           \
              __LINE__);                                                       \
      goto error;                                                              \
    }                                                                          \
  } while (0)

/* More local sizes than a kernel gets specialized work-group functions for. */
#define MAX_LOCAL_SIZE 40

static const char KernelSource[] =
    "__kernel void test_kernel(__global int *out, __local int *ids) {\n"
    "  size_t x = get_local_id(0), size = get_local_size(0);\n"
    "  ids[x] = get_global_id(0);\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  out[get_global_id(0)] = ids[(x + 1) % size] + 1000 * size;\n"
    "}\n";

int main(void) {
  cl_int output[MAX_LOCAL_SIZE * 2];
  cl_int err;
  cl_uint num_platforms;
  cl_platform_id *platforms = NULL;
  cl_context context = NULL;
  cl_command_queue queue = NULL;
  cl_program program = NULL;
  cl_kernel kernel = NULL;
  cl_mem output_buffer = NULL;
  int result = 1;

  err = clGetPlatformIDs(0, NULL, &num_platforms);
  CHECK_ERROR(err);
  if (num_platforms == 0) {
    puts("SKIP: no OpenCL platforms");
    return 77;
  }
  platforms = malloc(num_platforms * sizeof(*platforms));
  if (platforms == NULL)
    goto error;
  err = clGetPlatformIDs(num_platforms, platforms, NULL);
  CHECK_ERROR(err);

  cl_device_id device;
  err = clGetDeviceIDs(platforms[0], CL_DEVICE_TYPE_ALL, 1, &device, NULL);
  CHECK_ERROR(err);
  context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  CHECK_ERROR(err);
  const cl_queue_properties properties[] = {0};
  queue = clCreateCommandQueueWithProperties(context, device, properties, &err);
  CHECK_ERROR(err);

  const char *sources[] = {KernelSource};
  program = clCreateProgramWithSource(context, 1, sources, NULL, &err);
  CHECK_ERROR(err);
  err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
  if (err != CL_SUCCESS) {
    size_t log_size = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL,
                          &log_size);
    char *log = malloc(log_size);
    if (log != NULL) {
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size,
                            log, NULL);
      fprintf(stderr, "Build error:\n%s\n", log);
      free(log);
    }
    goto error;
  }
  kernel = clCreateKernel(program, "test_kernel", &err);
  CHECK_ERROR(err);
  output_buffer =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(output), NULL, &err);
  CHECK_ERROR(err);
  CHECK_ERROR(clSetKernelArg(kernel, 0, sizeof(output_buffer), &output_buffer));

  for (int round = 0; round < 2; ++round) {
    for (size_t local = 1; local <= MAX_LOCAL_SIZE; ++local) {
      const size_t global = 2 * local;
      CHECK_ERROR(clSetKernelArg(kernel, 1, local * sizeof(cl_int), NULL));
      CHECK_ERROR(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global,
                                         &local, 0, NULL, NULL));
      CHECK_ERROR(clEnqueueReadBuffer(queue, output_buffer, CL_TRUE, 0,
                                      sizeof(output), output, 0, NULL, NULL));
      for (size_t i = 0; i < global; ++i) {
        /* the global id of the next work-item in the group */
        const size_t group = i / local, next = (i % local + 1) % local;
        const cl_int expected = (cl_int)(group * local + next + 1000 * local);
        if (output[i] != expected) {
          fprintf(stderr, "local size %zu: output[%zu] = %d, expected %d\n",
                  local, i, output[i], expected);
          goto error;
        }
      }
    }
  }
  puts("OK");
  result = 0;

error:
  free(platforms);
  if (output_buffer != NULL)
    clReleaseMemObject(output_buffer);
  if (kernel != NULL)
    clReleaseKernel(kernel);
  if (program != NULL)
    clReleaseProgram(program);
  if (queue != NULL)
    clReleaseCommandQueue(queue);
  if (context != NULL)
    clReleaseContext(context);
  return result;
}
