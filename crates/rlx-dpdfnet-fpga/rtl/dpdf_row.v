// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// Row engine: `rlx_dpdfnet_core::net::row`, bit for bit. One output of a requantized
// matrix row: y = sat16(round((bias + w·x) · mul · 2^-shift)), optional ReLU.
//
// * int8 weights (wide = 0): the sum wraps to 32 bits like the core's i32 accumulator,
//   then `requant`; int16 weights (wide = 1): 64-bit sum, `requant_wide`. Both are the
//   exact rounded product (round half up), so one datapath serves both.
// * LANES multiply-accumulates per cycle. Operands come from two synchronous memories, one
//   beat (LANES weights, LANES inputs, sign-extended to 16 bits) per address, read one
//   cycle after `addr`. Lanes past `k` are ignored.
// * Pipelined: a row takes ceil(k / LANES) issue cycles; `ready` rises when its last beat
//   is issued, and the next row may start while this one drains. Results leave in order
//   on `done` / `y`, 5 cycles after their last beat.
module dpdf_row #(
    parameter LANES = 8
) (
    input  wire                   clk,
    input  wire                   rst,
    // job
    input  wire                   start,
    output wire                   ready,
    input  wire [15:0]            k,
    input  wire                   wide,
    input  wire                   relu,
    input  wire [6:0]             shift,
    input  wire signed [63:0]     bias,
    input  wire signed [31:0]     mul,
    // operands
    output wire [15:0]            addr,
    input  wire [LANES*16-1:0]    w_data,
    input  wire [LANES*16-1:0]    x_data,
    // result
    output reg                    done,
    output reg  signed [15:0]     y
);
    // Row parameters travel with each beat.
    localparam PW = 16 + 1 + 1 + 7 + 64 + 32;
    function [PW-1:0] pack(input [15:0] k_, input wide_, input relu_, input [6:0] sh_,
                           input [63:0] b_, input [31:0] m_);
        pack = {k_, wide_, relu_, sh_, b_, m_};
    endfunction

    // ---- issue --------------------------------------------------------------
    reg          issuing;
    reg [15:0]   ptr, beats;
    reg [PW-1:0] p0;
    assign ready = !issuing;
    assign addr  = ptr;

    // ---- stage 1: operands arrive -------------------------------------------
    reg          v1, first1, last1;
    reg [15:0]   b1;
    reg [PW-1:0] p1;

    // ---- stage 2: lane products summed ---------------------------------------
    reg                 v2, first2, last2;
    reg [PW-1:0]        p2;
    reg signed [47:0]   sum2;

    wire [15:0] k1 = p1[PW-1 -: 16];
    reg signed [47:0] tree;
    integer l;
    always @* begin
        tree = 0;
        for (l = 0; l < LANES; l = l + 1)
            if (b1 * LANES + l < k1)
                tree = tree + $signed(w_data[l*16 +: 16]) * $signed(x_data[l*16 +: 16]);
    end

    // ---- stage 3: accumulate --------------------------------------------------
    reg signed [63:0] acc;
    wire signed [63:0] bias2 = p2[63+32 -: 64];
    wire signed [63:0] acc_next = (first2 ? bias2 : acc) + $signed({{16{sum2[47]}}, sum2});

    // ---- stage 4: product, stage 5: round + saturate -------------------------
    reg                 v4;
    reg [PW-1:0]        p4;
    reg signed [63:0]   acc4;
    reg                 v5;
    reg                 relu5;
    reg [6:0]           sh5;
    reg signed [95:0]   prod5;

    wire signed [96:0] half    = 97'sd1 <<< (sh5 - 7'd1);
    wire signed [96:0] rounded = ($signed({prod5[95], prod5}) + half) >>> sh5;
    wire signed [15:0] sat     = rounded > 97'sd32767  ? 16'sh7fff :
                                 rounded < -97'sd32768 ? 16'sh8000 : rounded[15:0];

    always @(posedge clk) begin
        if (rst) begin
            issuing <= 0; v1 <= 0; v2 <= 0; v4 <= 0; v5 <= 0; done <= 0;
        end else begin
            // issue
            if (start && !issuing) begin
                issuing <= 1;
                ptr     <= 0;
                beats   <= (k + LANES - 1) / LANES;
                p0      <= pack(k, wide, relu, shift, bias, mul);
            end else if (issuing) begin
                ptr <= ptr + 1;
                if (ptr + 1 == beats) issuing <= 0;
            end
            v1     <= issuing;
            first1 <= ptr == 0;
            last1  <= ptr + 1 == beats;
            b1     <= ptr;
            p1     <= p0;
            // sum
            v2     <= v1;
            first2 <= first1;
            last2  <= last1;
            p2     <= p1;
            sum2   <= tree;
            // accumulate; hand the finished row on
            if (v2) acc <= acc_next;
            v4   <= v2 && last2;
            p4   <= p2;
            // int8 rows: the core's i32 accumulator wraps
            acc4 <= p2[PW-17] ? acc_next : {{32{acc_next[31]}}, acc_next[31:0]};
            // product
            v5    <= v4;
            relu5 <= p4[PW-18];
            sh5   <= p4[PW-19 -: 7];
            prod5 <= acc4 * $signed(p4[31:0]);
            // round, saturate, ReLU
            done <= v5;
            y    <= (relu5 && sat[15]) ? 16'sd0 : sat;
        end
    end
endmodule
