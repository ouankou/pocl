/* implicit_barriers_exits.cl -
   Tests that loops with several exits get implicit barriers if all the
   work-items leave them by the same exit in the same iteration.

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

__kernel void
test_kernel (void)
{
  int group_id = get_group_id (0);
  int local_id = get_local_id (0);

  /* All work-items execute two iterations: printed by iteration. */
#pragma nounroll
  for (int i = 0, k = group_id; i < 100 && k < 4; ++i, k += 2)
    printf ("same exit: iteration %d, LOCAL_ID=%d\n", i, local_id);
  barrier (CLK_LOCAL_MEM_FENCE);

  /* The second exit depends on the work-item: printed by work-item. */
#pragma nounroll
  for (int i = 0, k = group_id; i < 100 && k < 4 + local_id * 2; ++i, k += 2)
    printf ("own exit: iteration %d, LOCAL_ID=%d\n", i, local_id);
}
