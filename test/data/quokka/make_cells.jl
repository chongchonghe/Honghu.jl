# Writes `cells`, a checkpoint in Quokka's format whose values say where they belong, for
# test/test_quokka_io.jl: `julia test/data/quokka/make_cells.jl`. The domain is 3 x 4 x 6 cells
# in 4 boxes, split along y and z. Three are in one file, in Float64; the last is in a file of
# its own, in Float32 with one ghost cell around it.
value(q, i, j, k) = 1000q + 100i + 10j + k      # component and cell, all from 0
dir = joinpath(@__DIR__, "cells")
rm(dir; recursive=true, force=true)
level = mkpath(joinpath(dir, "Level_0"))
write(joinpath(dir, "Header"), "Checkpoint file for QuokkaCode\n0\n3\n0.5\n1.5\n")
boxes = [((0, 0, 0), (2, 1, 1)), ((0, 2, 0), (2, 3, 1)), ((0, 0, 2), (2, 1, 5)), ((0, 2, 2), (2, 3, 5))]
offsets = Int[]
for (b, (lo, hi)) in enumerate(boxes)
    F, order, g = b < 4 ? (Float64, "8 7 6 5 4 3 2 1", 0) : (Float32, "4 3 2 1", 1)
    b == 4 ? push!(offsets, 0) : push!(offsets, b == 1 ? 0 : filesize(joinpath(level, "Cell_D_00000")))
    lo, hi = lo .- g, hi .+ g
    open(joinpath(level, "Cell_D_0000$(b ÷ 4)"), "a") do io
        real = F == Float64 ? "64 11 52 0 1 12 0 1023" : "32 8 23 0 1 9 0 127"
        println(io, "FAB ((8, ($real)),($(sizeof(F)), ($order)))(($(join(lo, ","))) ($(join(hi, ","))) (0,0,0)) 6")
        for q in 0:5, k in lo[3]:hi[3], j in lo[2]:hi[2], i in lo[1]:hi[1]
            write(io, F(value(q, i, j, k)))
        end
    end
end
open(joinpath(level, "Cell_H"), "w") do io
    println(io, "1\n1\n6\n0\n(4 0")
    for (lo, hi) in boxes
        println(io, "(($(join(lo, ","))) ($(join(hi, ","))) (0,0,0))")
    end
    println(io, ")\n4")
    for b in 1:4
        println(io, "FabOnDisk: Cell_D_0000$(b ÷ 4) $(offsets[b])")
    end
end
