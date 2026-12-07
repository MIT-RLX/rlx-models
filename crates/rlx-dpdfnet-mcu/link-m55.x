/* QEMU mps3-an547 (SSE-300, Cortex-M55): vectors and code in ITCM at 0, the model, state
   and stack in DDR at 0x60000000. */
MEMORY {
  ITCM : ORIGIN = 0x00000000, LENGTH = 512K
  DDR  : ORIGIN = 0x60000000, LENGTH = 64M
}
ENTRY(reset)
SECTIONS {
  .vectors : { KEEP(*(.vectors)) } > ITCM
  .text    : { *(.text .text.*) }  > ITCM
  .rodata  : { *(.rodata .rodata.*) } > DDR
  .data    : { *(.data .data.*) } > DDR
  . = ALIGN(4);
  __bss_start = .;
  .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) } > DDR
  . = ALIGN(4);
  __bss_end = .;
  _stack_top = ORIGIN(DDR) + LENGTH(DDR);
  /DISCARD/ : { *(.ARM.exidx .ARM.exidx.*) *(.eh_frame) }
}
