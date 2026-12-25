/* implicit_barriers_many_exits.cl -
   Tests that the code behind loops with several exits is not replicated for
   each combination of exits. Otherwise, compiling this takes forever.

   Copyright (c) 2026 PoCL developers

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
*/

#define LOOP(START)                                                           \
  x = group_id + START;                                                       \
  _Pragma ("nounroll")                                                        \
  for (int i = 0; i < 20; ++i)                                                \
    {                                                                         \
      x = (x * 5 + 1) & 63;                                                   \
      if (x > 50)                                                             \
        break;                                                                \
      sum[x & 3] += x + local_id;                                             \
    }

__kernel void
test_kernel (void)
{
  int group_id = get_group_id (0);
  int local_id = get_local_id (0);
  int x, sum[4] = { 0, 0, 0, 0 };

  LOOP (1)
  LOOP (2)
  LOOP (3)
  LOOP (4)
  LOOP (5)
  LOOP (6)
  LOOP (7)
  LOOP (8)
  LOOP (9)
  LOOP (10)
  LOOP (11)
  LOOP (12)

  printf ("LOCAL_ID=%d: %d %d %d %d\n", local_id, sum[0], sum[1], sum[2],
          sum[3]);
}
