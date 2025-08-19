## What we have now

Everything we do depends on our [Rust bindings to XLA](../libs/noxla). We are using the [XLA tree](/openxla/xla) to build a static library with _just_ the bits of XLA that we need. 

We package this library and all the relevant header files into a tarball. The tarball gets downloaded by the [noxla Rust build script](../libs/noxla/build.rs) which also builds a [vendored](../libs/noxla/vendor/jaxlib) version of [jaxlib](https://github.com/jax-ml/jax/tree/main/jaxlib).

It's nearly impossible to figure out [how to build the XLA extension](/elodin-sys/xla) at the moment. We forked the [Elixir version](https://github.com/elixir-nx/xla) and adapted its build process but the whole thing is way too complicated. Both XLA and JAX use Bazel. We should use Bazel to build a combined XLA / jaxlib static library and link against that instead. 

## Upgrading

We need to simplify our build of the XLA extension library and make sure it builds jaxlib as well. 

We also need to update the [C++ code embedded in Rust](../libs/noxla/src/buffer.rs#L55) since the XLA / JAX code we are using is quite old and the [PJRT](https://openxla.org/xla/pjrt/cpp_api_overview) and other APIs have changed.

