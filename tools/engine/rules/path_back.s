# Path search: the way back to the start is checked once per tile, not once per neighbour.
#
# For every neighbour of a tile the search walks from that tile back to the start, to check the places where the
# unit would end a turn. Behind the tile itself the result is the same for all six neighbours. Long paths over this
# map made this walk the most expensive loop of the whole turn.
#
# If the walk behind this tile went well the last time, with the same parent, turns and flags, it ends here.
# The note is kept per thread, in bytes that Windows leaves to programs (TEB.UserReserved, E8 to FB): the tile, and
# its parent mixed with the search, its turns and flag.
#
# rdi: the neighbour, rbp: the tile, rcx: the place of the walk, r10d: turns there, dl: flag, r14: the search

at 1AA850 483BCF750D

    cmp rcx,rdi
    je {1AA855}                          # the original instructions
    cmp rcx,rbp
    jne {1AA862}
    mov rax,r14
    rol rax,20
    xor rax,[rcx]
    movzx ecx,dl
    lea ecx,[rcx+r10*2]
    shl rcx,50
    xor rax,rcx
    cmp gs:[0xE8],rbp
    jne 1f
    cmp gs:[0xF0],rax
    je {1AA892}                          # the end of the walk: all is well
1:  mov qword ptr gs:[0xE8],0            # unknown until the walk has ended well
    mov gs:[0xF0],rax
    mov rcx,rbp
    jmp {1AA862}

# The walk has ended well.

at 1AA892 4180BEF201000000

    mov gs:[0xE8],rbp
    cmp byte ptr [r14+0x1f2],0           # the original instruction
    jmp {1AA89A}
