# Path search: the place for a tile in the sorted list is looked for from the last place, not from the ends.
#
# The search keeps its open tiles in a list sorted by cost (+18; +8 is the next one, +10 the one before) and walks
# through it to find the place for a new one. With thousands of open tiles that is long. New tiles cost about as much
# as the last one, so its place is near.
#
# The place found must be the same, or the path could be another one of equal length. Tiles of the same cost are in no
# strict order (+1C decides, but a tile that gets cheaper moves by +18 only). So this only passes tiles that surely
# cost less (from the front) or more (from the back), and the original walk does the rest.
#
# The last tile and its search are in gs:[100] and gs:[108] (TEB.UserReserved, see path_back.s). path_tiles.s clears
# them at the start of a search. Only a tile that is still open (+34 is 0) counts.
#
# r8: the new tile, r9d: its cost, r10: the search, r11: the front, rbx: the back, rcx: where to start

# From the front: start at the first tile that does not cost less. rdx is the one before it, 0 at the front.

at 57B37 498BCB660F1F440000

    mov rcx,r11                          # the original instruction
    mov rax,gs:[0x100]
    mov gs:[0x100],r8
    test rax,rax
    je 9f
    cmp gs:[0x108],r10
    jne 9f
    cmp word ptr [rax+0x34],0
    jne 9f
    cmp [rax+0x18],r9d
    jge 2f
1:  mov rdx,rax                          # it costs less: on
    mov rax,[rax+8]
    test rax,rax
    je {57B5F}
    cmp [rax+0x18],r9d
    jl 1b
    mov rcx,rax
    jmp {57B40}
2:  mov rcx,rax                          # it does not: back
    mov rax,[rax+0x10]
    test rax,rax
    je 3f
    cmp [rax+0x18],r9d
    jge 2b
    mov rdx,rax
    jmp {57B40}
3:  xor edx,edx
    jmp {57B40}
9:  mov gs:[0x108],r10
    jmp {57B40}

# From the back: start at the last tile that does not cost more. rdx is the one after it, 0 at the back.

at 57A99 488BCB4885DB

    mov rcx,rbx                          # the original instructions
    test rbx,rbx
    je {57AC0}
    mov rax,gs:[0x100]
    mov gs:[0x100],r8
    test rax,rax
    je 9f
    cmp gs:[0x108],r10
    jne 9f
    cmp word ptr [rax+0x34],0
    jne 9f
    cmp [rax+0x18],r9d
    jle 2f
1:  mov rdx,rax                          # it costs more: back
    mov rax,[rax+0x10]
    test rax,rax
    je {57AC0}
    cmp [rax+0x18],r9d
    jg 1b
    mov rcx,rax
    jmp {57AA1}
2:  mov rcx,rax                          # it does not: on
    mov rax,[rax+8]
    test rax,rax
    je 3f
    cmp [rax+0x18],r9d
    jle 2b
    mov rdx,rax
    jmp {57AA1}
3:  xor edx,edx
    jmp {57AA1}
9:  mov gs:[0x108],r10
    jmp {57AA1}
