/* QEMU rv32 `virt`: RAM at 0x80000000 (64 MB with -m 64M). */
MEMORY {
  RAM : ORIGIN = 0x80000000, LENGTH = 64M
}
ENTRY(_start)
SECTIONS {
  .init  : { KEEP(*(.init)) }        > RAM
  .text  : { *(.text .text.*) }      > RAM
  .rodata : { *(.rodata .rodata.*) *(.srodata .srodata.*) } > RAM
  .data  : { *(.data .data.*) *(.sdata .sdata.*) } > RAM
  . = ALIGN(4);
  __bss_start = .;
  .bss (NOLOAD) : { *(.bss .bss.*) *(.sbss .sbss.*) *(COMMON) } > RAM
  . = ALIGN(4);
  __bss_end = .;
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
  /DISCARD/ : { *(.eh_frame .eh_frame_hdr) }
}
