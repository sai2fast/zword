//! Facts of the public DirectX 7 interfaces, used to give calls through them
//! their argument count: IIDs, the order of the methods and the number of
//! their parameters, taken from the interface declarations in Wine's headers.
//!
//! Each interface has its IID as 16 bytes in memory order (Data1, Data2 and
//! Data3 little-endian, then Data4 as written). Each method is keyed by its
//! vtable slot in bytes. `words` counts the stack words of a stdcall call,
//! Self included, one word per parameter. `out` lists the parameters typed
//! `IXxx **` whose IXxx is itself in this table, as (parameter index with
//! Self = 0, index into `INTERFACES`): the callee writes an object of that
//! interface there.

/// One method of a DirectX 7 interface.
pub(crate) struct Method {
    /// Vtable offset in bytes; a multiple of 4.
    pub slot: u32,
    // The name labels the row; the tests read it.
    #[allow(dead_code)]
    pub name: &'static str,
    /// Stack words of the stdcall call, Self included.
    pub words: u8,
    /// (parameter index with Self = 0, index into `INTERFACES`).
    pub out: &'static [(u8, u8)],
}

/// One DirectX 7 interface.
pub(crate) struct Interface {
    // The name labels the row; the tests read it.
    #[allow(dead_code)]
    pub name: &'static str,
    /// The IID in memory order.
    pub iid: [u8; 16],
    pub methods: &'static [Method],
}

/// The DirectX 7 interfaces Zword knows, in table order.
pub(crate) const INTERFACES: &[Interface] = &[
    Interface {
        name: "IDirectDraw7",
        iid: [
            0xc0, 0x5e, 0xe6, 0x15, 0x9c, 0x3b, 0xd2, 0x11, 0xb9, 0x2f, 0x00, 0x60, 0x97, 0x97,
            0xea, 0x5b,
        ],
        methods: &[
            Method {
                slot: 0x0,
                name: "QueryInterface",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x4,
                name: "AddRef",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x8,
                name: "Release",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0xc,
                name: "Compact",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x10,
                name: "CreateClipper",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x14,
                name: "CreatePalette",
                words: 5,
                out: &[],
            },
            Method {
                slot: 0x18,
                name: "CreateSurface",
                words: 4,
                out: &[(2, 1)],
            },
            Method {
                slot: 0x1c,
                name: "DuplicateSurface",
                words: 3,
                out: &[(2, 1)],
            },
            Method {
                slot: 0x20,
                name: "EnumDisplayModes",
                words: 5,
                out: &[],
            },
            Method {
                slot: 0x24,
                name: "EnumSurfaces",
                words: 5,
                out: &[],
            },
            Method {
                slot: 0x28,
                name: "FlipToGDISurface",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x2c,
                name: "GetCaps",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x30,
                name: "GetDisplayMode",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x34,
                name: "GetFourCCCodes",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x38,
                name: "GetGDISurface",
                words: 2,
                out: &[(1, 1)],
            },
            Method {
                slot: 0x3c,
                name: "GetMonitorFrequency",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x40,
                name: "GetScanLine",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x44,
                name: "GetVerticalBlankStatus",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x48,
                name: "Initialize",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x4c,
                name: "RestoreDisplayMode",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x50,
                name: "SetCooperativeLevel",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x54,
                name: "SetDisplayMode",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x58,
                name: "WaitForVerticalBlank",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x5c,
                name: "GetAvailableVidMem",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x60,
                name: "GetSurfaceFromDC",
                words: 3,
                out: &[(2, 1)],
            },
            Method {
                slot: 0x64,
                name: "RestoreAllSurfaces",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x68,
                name: "TestCooperativeLevel",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x6c,
                name: "GetDeviceIdentifier",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x70,
                name: "StartModeTest",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x74,
                name: "EvaluateMode",
                words: 3,
                out: &[],
            },
        ],
    },
    Interface {
        name: "IDirectDrawSurface7",
        iid: [
            0x80, 0x5a, 0x67, 0x06, 0x9b, 0x3b, 0xd2, 0x11, 0xb9, 0x2f, 0x00, 0x60, 0x97, 0x97,
            0xea, 0x5b,
        ],
        methods: &[
            Method {
                slot: 0x0,
                name: "QueryInterface",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x4,
                name: "AddRef",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x8,
                name: "Release",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0xc,
                name: "AddAttachedSurface",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x10,
                name: "AddOverlayDirtyRect",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x14,
                name: "Blt",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x18,
                name: "BltBatch",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x1c,
                name: "BltFast",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x20,
                name: "DeleteAttachedSurface",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x24,
                name: "EnumAttachedSurfaces",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x28,
                name: "EnumOverlayZOrders",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x2c,
                name: "Flip",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x30,
                name: "GetAttachedSurface",
                words: 3,
                out: &[(2, 1)],
            },
            Method {
                slot: 0x34,
                name: "GetBltStatus",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x38,
                name: "GetCaps",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x3c,
                name: "GetClipper",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x40,
                name: "GetColorKey",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x44,
                name: "GetDC",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x48,
                name: "GetFlipStatus",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x4c,
                name: "GetOverlayPosition",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x50,
                name: "GetPalette",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x54,
                name: "GetPixelFormat",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x58,
                name: "GetSurfaceDesc",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x5c,
                name: "Initialize",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x60,
                name: "IsLost",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x64,
                name: "Lock",
                words: 5,
                out: &[],
            },
            Method {
                slot: 0x68,
                name: "ReleaseDC",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x6c,
                name: "Restore",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x70,
                name: "SetClipper",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x74,
                name: "SetColorKey",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x78,
                name: "SetOverlayPosition",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x7c,
                name: "SetPalette",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x80,
                name: "Unlock",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x84,
                name: "UpdateOverlay",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x88,
                name: "UpdateOverlayDisplay",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x8c,
                name: "UpdateOverlayZOrder",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x90,
                name: "GetDDInterface",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x94,
                name: "PageLock",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x98,
                name: "PageUnlock",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x9c,
                name: "SetSurfaceDesc",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0xa0,
                name: "SetPrivateData",
                words: 5,
                out: &[],
            },
            Method {
                slot: 0xa4,
                name: "GetPrivateData",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0xa8,
                name: "FreePrivateData",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xac,
                name: "GetUniquenessValue",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xb0,
                name: "ChangeUniquenessValue",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0xb4,
                name: "SetPriority",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xb8,
                name: "GetPriority",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xbc,
                name: "SetLOD",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xc0,
                name: "GetLOD",
                words: 2,
                out: &[],
            },
        ],
    },
    Interface {
        name: "IDirect3D7",
        iid: [
            0x77, 0x9e, 0x04, 0xf5, 0x61, 0x48, 0xd2, 0x11, 0xa4, 0x07, 0x00, 0xa0, 0xc9, 0x06,
            0x29, 0xa8,
        ],
        methods: &[
            Method {
                slot: 0x0,
                name: "QueryInterface",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x4,
                name: "AddRef",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x8,
                name: "Release",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0xc,
                name: "EnumDevices",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x10,
                name: "CreateDevice",
                words: 4,
                out: &[(3, 3)],
            },
            Method {
                slot: 0x14,
                name: "CreateVertexBuffer",
                words: 4,
                out: &[(2, 4)],
            },
            Method {
                slot: 0x18,
                name: "EnumZBufferFormats",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x1c,
                name: "EvictManagedTextures",
                words: 1,
                out: &[],
            },
        ],
    },
    Interface {
        name: "IDirect3DDevice7",
        iid: [
            0x79, 0x9e, 0x04, 0xf5, 0x61, 0x48, 0xd2, 0x11, 0xa4, 0x07, 0x00, 0xa0, 0xc9, 0x06,
            0x29, 0xa8,
        ],
        methods: &[
            Method {
                slot: 0x0,
                name: "QueryInterface",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x4,
                name: "AddRef",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x8,
                name: "Release",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0xc,
                name: "GetCaps",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x10,
                name: "EnumTextureFormats",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x14,
                name: "BeginScene",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x18,
                name: "EndScene",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x1c,
                name: "GetDirect3D",
                words: 2,
                out: &[(1, 2)],
            },
            Method {
                slot: 0x20,
                name: "SetRenderTarget",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x24,
                name: "GetRenderTarget",
                words: 2,
                out: &[(1, 1)],
            },
            Method {
                slot: 0x28,
                name: "Clear",
                words: 7,
                out: &[],
            },
            Method {
                slot: 0x2c,
                name: "SetTransform",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x30,
                name: "GetTransform",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x34,
                name: "SetViewport",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x38,
                name: "MultiplyTransform",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x3c,
                name: "GetViewport",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x40,
                name: "SetMaterial",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x44,
                name: "GetMaterial",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x48,
                name: "SetLight",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x4c,
                name: "GetLight",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x50,
                name: "SetRenderState",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x54,
                name: "GetRenderState",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x58,
                name: "BeginStateBlock",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x5c,
                name: "EndStateBlock",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x60,
                name: "PreLoad",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x64,
                name: "DrawPrimitive",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x68,
                name: "DrawIndexedPrimitive",
                words: 8,
                out: &[],
            },
            Method {
                slot: 0x6c,
                name: "SetClipStatus",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x70,
                name: "GetClipStatus",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x74,
                name: "DrawPrimitiveStrided",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x78,
                name: "DrawIndexedPrimitiveStrided",
                words: 8,
                out: &[],
            },
            Method {
                slot: 0x7c,
                name: "DrawPrimitiveVB",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x80,
                name: "DrawIndexedPrimitiveVB",
                words: 8,
                out: &[],
            },
            Method {
                slot: 0x84,
                name: "ComputeSphereVisibility",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0x88,
                name: "GetTexture",
                words: 3,
                out: &[(2, 1)],
            },
            Method {
                slot: 0x8c,
                name: "SetTexture",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x90,
                name: "GetTextureStageState",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x94,
                name: "SetTextureStageState",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x98,
                name: "ValidateDevice",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x9c,
                name: "ApplyStateBlock",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xa0,
                name: "CaptureStateBlock",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xa4,
                name: "DeleteStateBlock",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0xa8,
                name: "CreateStateBlock",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0xac,
                name: "Load",
                words: 6,
                out: &[],
            },
            Method {
                slot: 0xb0,
                name: "LightEnable",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0xb4,
                name: "GetLightEnable",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0xb8,
                name: "SetClipPlane",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0xbc,
                name: "GetClipPlane",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0xc0,
                name: "GetInfo",
                words: 4,
                out: &[],
            },
        ],
    },
    Interface {
        name: "IDirect3DVertexBuffer7",
        iid: [
            0x7d, 0x9e, 0x04, 0xf5, 0x61, 0x48, 0xd2, 0x11, 0xa4, 0x07, 0x00, 0xa0, 0xc9, 0x06,
            0x29, 0xa8,
        ],
        methods: &[
            Method {
                slot: 0x0,
                name: "QueryInterface",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x4,
                name: "AddRef",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x8,
                name: "Release",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0xc,
                name: "Lock",
                words: 4,
                out: &[],
            },
            Method {
                slot: 0x10,
                name: "Unlock",
                words: 1,
                out: &[],
            },
            Method {
                slot: 0x14,
                name: "ProcessVertices",
                words: 8,
                out: &[],
            },
            Method {
                slot: 0x18,
                name: "GetVertexBufferDesc",
                words: 2,
                out: &[],
            },
            Method {
                slot: 0x1c,
                name: "Optimize",
                words: 3,
                out: &[],
            },
            Method {
                slot: 0x20,
                name: "ProcessVerticesStrided",
                words: 8,
                out: &[],
            },
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::INTERFACES;

    fn index(name: &str) -> usize {
        INTERFACES.iter().position(|i| i.name == name).unwrap()
    }

    #[test]
    fn directx_method_counts_match_the_declarations() {
        let counts: Vec<usize> = INTERFACES.iter().map(|i| i.methods.len()).collect();
        assert_eq!(counts, vec![30, 49, 8, 49, 9]);
    }

    #[test]
    fn directx_create_device_takes_four_words_and_returns_a_device() {
        let d3d = &INTERFACES[index("IDirect3D7")];
        let create = d3d.methods.iter().find(|m| m.slot == 0x10).unwrap();
        assert_eq!(create.name, "CreateDevice");
        assert_eq!(create.words, 4);
        let (last, iface) = *create.out.last().unwrap();
        assert_eq!(last, 3);
        assert_eq!(INTERFACES[iface as usize].name, "IDirect3DDevice7");
    }
}
