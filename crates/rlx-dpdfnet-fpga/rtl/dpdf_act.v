// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// Activation unit: `rlx_dpdfnet_core::fixed::{tanh_q15, sigmoid_q15}`, bit for bit. `x` at
// scale 2^-q in, Q15 out; one job per cycle, results 3 cycles later in order. The table is
// the model's (`tanh.hex`, 2049 Q15 entries: tanh(i / 256)).
module dpdf_act #(
    parameter TANH_FILE = "tanh.hex"
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               valid,
    input  wire signed [31:0] x,
    input  wire signed [7:0]  q,
    input  wire               sigmoid,
    output reg                done,
    output reg  signed [15:0] y
);
    reg signed [15:0] table0 [0:2048];
    reg signed [15:0] table1 [0:2048];
    initial begin
        $readmemh(TANH_FILE, table0);
        $readmemh(TANH_FILE, table1);
    end

    // ---- stage 1: to Q12 (8 bits of index, 4 of interpolation) -----------------
    // sigmoid(x) = (1 + tanh(x / 2)) / 2: tanh at scale q + 1.
    wire signed [8:0]  s  = $signed({q[7], q}) + $signed({8'd0, sigmoid}) - 9'sd12;
    wire signed [63:0] xe = {{32{x[31]}}, x};
    wire signed [63:0] v  = s > 0 ? (xe + (64'sd1 <<< (s - 1))) >>> s : xe <<< (-s);
    wire        [63:0] a  = v[63] ? -v : v;
    reg               v1, sig1, neg1, sat1;
    reg [11:0]        idx1;
    reg [3:0]         frac1;

    // ---- stage 2: table reads --------------------------------------------------
    reg               v2, sig2, neg2, sat2;
    reg [3:0]         frac2;
    reg signed [15:0] t0, t1;

    wire signed [16:0] d      = t1 - t0;
    wire signed [21:0] interp = $signed({{6{t0[15]}}, t0}) + ((d * $signed({1'b0, frac2}) + 22'sd8) >>> 4);
    wire signed [16:0] mag    = sat2 ? 17'sd32767 : interp[16:0];
    wire signed [16:0] th     = neg2 ? -mag : mag;
    wire               unused = &{1'b0, interp[21:17]};  // |interp| <= 32767
    wire signed [17:0] sg     = (18'sd32768 + th + 18'sd1) >>> 1;

    always @(posedge clk) begin
        if (rst) begin
            v1 <= 0; v2 <= 0; done <= 0;
        end else begin
            v1    <= valid;
            sig1  <= sigmoid;
            neg1  <= v[63];
            sat1  <= a[63:4] >= 60'd2048;
            idx1  <= a[63:4] >= 60'd2048 ? 12'd0 : a[15:4];
            frac1 <= a[3:0];

            v2    <= v1;
            sig2  <= sig1;
            neg2  <= neg1;
            sat2  <= sat1;
            frac2 <= frac1;
            t0    <= table0[idx1];
            t1    <= table1[idx1 + 12'd1];

            done <= v2;
            y    <= !sig2 ? th[15:0] : (sg > 18'sd32767 ? 16'sh7fff : sg[15:0]);
        end
    end
endmodule
