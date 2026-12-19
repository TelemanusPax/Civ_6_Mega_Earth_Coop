# AI: the tiles of one landmass are found faster when the AI looks for places to settle.
#
# Each AI rates the tiles of each landmass, one landmass at a time, 8000 times per turn. Every time the game asked
# each of the 26680 tiles of the map, through a function call, whether it belongs to that landmass, also when all of its
# tiles (there are often fewer than ten) had been found long before.
#
# The loop is the same, without the function call, and ends with the last tile of the landmass. The number of its tiles
# is the size of the list that is filled (+40).
#
# rbx: the search, rsi: the map, edi: the tile's number, ebp: tiles found so far

at 4B2A10 4C8B068BD7488BCE

    cmp ebp,[rbx+0x40]
    jae {4B2A81}                         # all found: the end of the loop
    mov r8d,[rsi+0x30]                   # number of tiles
    mov ecx,[rbx+0x2c]                   # the landmass
    mov eax,edi
    lea rax,[rax+rax*4]
    shl rax,4
    add rax,[rsi+0x1a8]                  # the tile
1:  mov rdx,[rax+0x18]
    test rdx,rdx
    je 2f
    cmp [rdx],ecx
    je 3f
2:  add rax,0x50
    inc edi
    cmp edi,r8d
    jl 1b
    jmp {4B2A81}
3:  mov r9,rax
    jmp {4B2A37}
