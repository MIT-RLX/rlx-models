// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! Bare-metal firmware: integer DPDFNet (`rlx-dpdfnet-core`) on a microcontroller core, no
//! OS, no allocator, no floating point.
//!
//! Runs under QEMU on two boards:
//!
//! * `virt`, rv32imc — the ISA of an ESP32-C3/C6 (`riscv32imafc`: ESP32-P4);
//! * `mps3-an547`, a Cortex-M55 (`thumbv8m.main-none-eabihf`).
//!
//! It runs the vectors `rlx_dpdfnet::embedded` wrote on the host (int16 PCM in, the host
//! core's int16 PCM out) frame by frame and counts output samples that differ: the integer
//! arithmetic is the same on every target, so the count must be zero.
//!
//! Timing comes from instruction counts (`tools/insn.c`, a QEMU plugin) rather than the
//! cycle counter, which on QEMU follows the host clock. A phase word selects what runs, so
//! one run's total is one phase's cost: 0 checks and prints, 1 runs the frames only, 2
//! runs nothing (the harness baseline to subtract).

#![no_std]
#![no_main]

use core::mem::MaybeUninit;
use core::panic::PanicInfo;

use rlx_dpdfnet_core::model::Model;
use rlx_dpdfnet_core::net::{State, step};

// ---- the model and the vectors -------------------------------------------

#[repr(C, align(4))]
struct Aligned<T: ?Sized>(T);

#[cfg(not(feature = "narrowband"))]
macro_rules! model {
    () => {
        "baseline"
    };
}
#[cfg(feature = "narrowband")]
macro_rules! model {
    () => {
        "dpdfnet2_8khz"
    };
}
macro_rules! data {
    ($f:literal) => {
        concat!(env!("CARGO_MANIFEST_DIR"), "/data/", model!(), "/", $f)
    };
}

/// The exported model, read from where `embedded_export` writes it (not copied here).
static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../weights/audio/dpdfnet/",
    model!(),
    ".rdpf"
)));
static PCM: &Aligned<[u8]> = &Aligned(*include_bytes!(data!("pcm.bin")));
static OUT: &Aligned<[u8]> = &Aligned(*include_bytes!(data!("out.bin")));

fn sample(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}

/// ~200 kB: zeroed in `.bss` and reset in place, never built on the stack.
static mut STATE: MaybeUninit<State> = MaybeUninit::zeroed();

// ---- platform: QEMU rv32 `virt` ------------------------------------------

#[cfg(target_arch = "riscv32")]
mod platform {
    core::arch::global_asm!(
        r#"
        .section .init
        .globl _start
    _start:
        la   sp, _stack_top
        li   t0, 0x2000                 // mstatus.FS = Initial (no-op without F)
        csrs mstatus, t0
        la   t0, __bss_start
        la   t1, __bss_end
    1:  bgeu t0, t1, 2f
        sw   zero, 0(t0)
        addi t0, t0, 4
        j    1b
    2:  call rust_main
    3:  j    3b
    "#
    );

    const UART: *mut u8 = 0x1000_0000 as *mut u8;
    const FINISHER: *mut u32 = 0x0010_0000 as *mut u32;
    const PHASE: *const u32 = 0x83F0_0000 as *const u32;

    pub fn putc(c: u8) {
        unsafe { UART.write_volatile(c) }
    }

    pub fn phase() -> u32 {
        unsafe { PHASE.read_volatile() }
    }

    pub fn exit(code: u32) -> ! {
        unsafe {
            FINISHER.write_volatile(if code == 0 {
                0x5555
            } else {
                0x3333 | (code << 16)
            })
        }
        loop {
            core::hint::spin_loop();
        }
    }

    pub const NAME: &str = "rv32 (QEMU virt)";
}

// ---- platform: QEMU mps3-an547, Cortex-M55 ------------------------------

#[cfg(target_arch = "arm")]
mod platform {
    unsafe extern "C" {
        static _stack_top: u32;
        static mut __bss_start: u32;
        static mut __bss_end: u32;
    }

    #[repr(C)]
    pub struct Vectors {
        sp: *const u32,
        reset: unsafe extern "C" fn() -> !,
        rest: [unsafe extern "C" fn() -> !; 14],
    }
    unsafe impl Sync for Vectors {}

    unsafe extern "C" fn fault() -> ! {
        crate::print("FAULT\n");
        exit(3)
    }

    #[unsafe(link_section = ".vectors")]
    #[unsafe(no_mangle)]
    pub static VECTORS: Vectors = Vectors {
        sp: &raw const _stack_top,
        reset,
        rest: [fault; 14],
    };

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn reset() -> ! {
        unsafe {
            // FPU and the M-profile vector extension: full access (CPACR CP10/CP11).
            let cpacr = 0xE000_ED88 as *mut u32;
            cpacr.write_volatile(cpacr.read_volatile() | (0xF << 20));
            let mut p = &raw mut __bss_start;
            while p < &raw mut __bss_end {
                p.write_volatile(0);
                p = p.add(1);
            }
            crate::rust_main()
        }
    }

    /// Arm semihosting call (`bkpt 0xab`).
    fn semihost(op: u32, arg: *const u8) -> u32 {
        let r: u32;
        unsafe {
            core::arch::asm!("bkpt 0xab", inout("r0") op => r, in("r1") arg, options(nostack));
        }
        r
    }

    pub fn putc(c: u8) {
        semihost(0x03, &c);
    }

    const PHASE: *const u32 = 0x63F0_0000 as *const u32;

    pub fn phase() -> u32 {
        unsafe { PHASE.read_volatile() }
    }

    pub fn exit(code: u32) -> ! {
        // SYS_EXIT_EXTENDED: ADP_Stopped_ApplicationExit and the code.
        let block = [0x20026u32, code];
        semihost(0x20, block.as_ptr().cast());
        loop {
            core::hint::spin_loop();
        }
    }

    pub const NAME: &str = "Cortex-M55 (QEMU mps3-an547)";
}

use platform::{exit, phase, putc};

fn print(s: &str) {
    for b in s.bytes() {
        putc(b);
    }
}

fn print_u32(mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    for &b in &buf[i..] {
        putc(b);
    }
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    print("PANIC\n");
    exit(2)
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_main() -> ! {
    let Ok(m) = Model::parse(&MODEL.0) else {
        print("model does not parse\n");
        exit(4)
    };
    let hop = m.dims.hop;
    let frames = PCM.0.len() / 2 / hop;
    // SAFETY: single-threaded; zeroed bytes are a valid `State` (`State::reset`).
    let st = unsafe { &mut *(&raw mut STATE).cast::<State>() };
    st.reset(&m);
    let sel = phase();
    let mut out = [0i16; 160];
    let mut pcm = [0i16; 160];
    if sel == 2 {
        exit(0);
    }
    let mut bad = 0u32;
    for f in 0..frames {
        for (i, p) in pcm[..hop].iter_mut().enumerate() {
            *p = sample(&PCM.0, f * hop + i);
        }
        step(&m, st, &pcm[..hop], &mut out[..hop]);
        if sel == 0 {
            for (i, &o) in out[..hop].iter().enumerate() {
                if o != sample(&OUT.0, f * hop + i) {
                    bad += 1;
                }
            }
        }
    }
    if sel == 0 {
        print("rlx-dpdfnet-core on ");
        print(platform::NAME);
        print("\n  model ");
        print_u32(MODEL.0.len() as u32 / 1024);
        print(" kB, ");
        print_u32(m.dims.n_fft as u32 * 50);
        print(" Hz, ");
        print_u32(frames as u32);
        print(" frames of 10 ms\n  output samples differing from the host: ");
        print_u32(bad);
        print(if bad == 0 {
            "  (bit-exact)\n"
        } else {
            "  MISMATCH\n"
        });
    }
    exit(if bad == 0 { 0 } else { 1 })
}
