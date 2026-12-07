// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// Runs `act.hex` (`fpga_vectors`) through `dpdf_act`, one job per cycle, and compares
// every result with the core's `tanh_q15` / `sigmoid_q15`.
`timescale 1ns/1ps
module tb_act;
    parameter VECTORS = "act.hex";
    parameter TANH_FILE = "tanh.hex";
    localparam WORDS = 1 << 16;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg  [31:0] vec [0:WORDS-1];
    reg         valid = 0, sigmoid = 0;
    reg  signed [31:0] x = 0;
    reg  signed [7:0]  q = 0;
    wire        done;
    wire signed [15:0] y;

    dpdf_act #(.TANH_FILE(TANH_FILE)) dut (
        .clk(clk), .rst(rst), .valid(valid), .x(x), .q(q), .sigmoid(sigmoid), .done(done), .y(y));

    integer jobs, j, got = 0, bad = 0;
    always @(posedge clk) if (done) begin
        if (y !== $signed(vec[2 + 2*got][31:16])) begin
            bad = bad + 1;
            if (bad <= 5) $display("  job %0d: x %0d q %0d sigmoid %0d: got %0d, want %0d", got,
                $signed(vec[1 + 2*got]), $signed(vec[2 + 2*got][7:0]), vec[2 + 2*got][8], y,
                $signed(vec[2 + 2*got][31:16]));
        end
        got = got + 1;
    end

    initial begin
        $readmemh(VECTORS, vec);
        jobs = vec[0];
        repeat (2) @(posedge clk);
        rst = 0;
        for (j = 0; j < jobs; j = j + 1) begin
            @(negedge clk);
            valid = 1;
            x = vec[1 + 2*j];
            q = vec[2 + 2*j][7:0];
            sigmoid = vec[2 + 2*j][8];
        end
        @(negedge clk);
        valid = 0;
        while (got < jobs) @(negedge clk);
        $display("dpdf_act: %0d tanh/sigmoid jobs, %0d differ from the core", jobs, bad);
        $finish;
    end
endmodule
