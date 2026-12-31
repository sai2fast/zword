# `zword traits`: graphics interfaces

```
zword traits game.exe --only graphics-api   # built by tests/traits_graphics.rs; one of two findings shown
```

```json
{"path":"game.exe","kind":"pe","findings":[{"criterion":"graphics-api","name":"Direct3D 11","certainty":"observed","evidence":[{"what":"D3D11.dll","file_offset":712}]}],"checked":["graphics-api"],"not_applicable":[],"not_checked":[]}
```

The import table at file offset 712 names `D3D11.dll`, so the loader brings it in before the program starts. It does not show that the program draws with it, and an interface opened later with `LoadLibrary` is not listed.
