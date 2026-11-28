# Third-party notices

## BLASter

The LLL and deep-LLL reduction in the `lll` module of the latred crate (`crates/latred/src/lll`
in the repository) is ported from BLASter, commit `a3ce954` (https://github.com/ludopulles/BLASter): the segment kernels from
`core/lattice_reduction.cpp`, Seysen's reduction, size reduction and their tree of intervals from
`src/blaster/size_reduction.py`, and the main loop from `src/blaster/blaster.py`. BLASter is
distributed under the following license.

```text
MIT License

Copyright (c) 2025  Leo Ducas, Ludo Pulles, Marc Stevens

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
