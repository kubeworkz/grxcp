# showcase

Written by `tools/showcase/publish.sh` and force-pushed on every
passing SHOWCASE GATE: the recorded workload, one directory per backend,
each with a `manifest.json` of the build SHA, tool versions and file
digests. A bundle that does not validate is never published. A dirty
bundle is refused unless --allow-dirty is given.

Backends: rtlsim simx.

Source commit: 317b317554dcf2337c514c7068b98d99027502ae.
