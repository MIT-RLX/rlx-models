// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// Runs `rows.hex` (`cargo run -p rlx-dpdfnet --example fpga_vectors`) through `dpdf_row`
// back to back and compares every result with the core's. Prints mismatches and cycles.
`timescale 1ns/1ps
module tb_row;
    parameter LANES = 8;
    parameter VECTORS = "rows.hex";
    localparam WORDS = 1 << 20, BEATS = 4096, JOBS = 4096;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg  [31:0] vec [0:WORDS-1];
    reg  [LANES*16-1:0] wram [0:BEATS-1];
    reg  [LANES*16-1:0] xram [0:BEATS-1];
    reg  [LANES*16-1:0] w_data, x_data;
    wire [15:0] addr;
    always @(posedge clk) begin
        w_data <= wram[addr];
        x_data <= xram[addr];
    end

    reg         start = 0, wide = 0, relu = 0;
    reg  [15:0] k = 0;
    reg  [6:0]  shift = 1;
    reg  signed [63:0] bias = 0;
    reg  signed [31:0] mul = 0;
    wire        ready, done;
    wire signed [15:0] y;

    dpdf_row #(.LANES(LANES)) dut (
        .clk(clk), .rst(rst), .start(start), .ready(ready), .k(k), .wide(wide), .relu(relu),
        .shift(shift), .bias(bias), .mul(mul), .addr(addr), .w_data(w_data), .x_data(x_data),
        .done(done), .y(y));

    reg signed [15:0] expect [0:JOBS-1];
    integer jobs, j, p, i, got = 0, bad = 0, macs = 0, cycles = 0, t0;

    // Results arrive in order.
    always @(posedge clk) if (done) begin
        if (y !== expect[got]) begin
            bad = bad + 1;
            if (bad <= 5) $display("  job %0d: got %0d, want %0d", got, y, expect[got]);
        end
        got = got + 1;
    end

    task load_halves(input integer n, input integer which);
        integer m, wd;
        reg [15:0] h;
        begin
            for (m = 0; m < BEATS; m = m + 1) if (m * LANES < n + LANES) begin
                if (which == 0) wram[m] = 0; else xram[m] = 0;
            end
            for (m = 0; m < n; m = m + 1) begin
                wd = vec[p + m / 2];
                h = (m % 2) ? wd[31:16] : wd[15:0];
                if (which == 0) wram[m / LANES][(m % LANES)*16 +: 16] = h;
                else            xram[m / LANES][(m % LANES)*16 +: 16] = h;
            end
            p = p + (n + 1) / 2;
        end
    endtask

    initial begin
        $readmemh(VECTORS, vec);
        jobs = vec[0];
        p = 1;
        repeat (2) @(posedge clk);
        rst = 0;
        @(negedge clk);
        t0 = $time;
        for (j = 0; j < jobs; j = j + 1) begin
            while (!ready) @(negedge clk);
            k     = vec[p][15:0];
            wide  = vec[p][16];
            relu  = vec[p][17];
            shift = vec[p][30:24];
            bias  = {vec[p+2], vec[p+1]};
            mul   = vec[p+3];
            expect[j] = vec[p+4][15:0];
            p = p + 5;
            load_halves(k, 0);
            load_halves(k, 1);
            macs = macs + k;
            start = 1;
            @(negedge clk);
            start = 0;
        end
        while (got < jobs) @(negedge clk);
        cycles = ($time - t0) / 10;
        $display("dpdf_row LANES=%0d: %0d rows, %0d differ from the core; %0d cycles for %0d MACs",
                 LANES, jobs, bad, cycles, macs);
        $finish;
    end
endmodule
