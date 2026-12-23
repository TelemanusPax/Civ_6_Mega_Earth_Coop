# The AI's jobs: the yields of a tile are found out once per round of jobs, not once for every place that is looked at.
#
# To choose places for new cities the AI looks at every tile of a region, and for each one adds up the yields of all
# tiles around it. So the yields of the same tile were found out up to 91 times, each time with its terrain, resource,
# improvement, district, policies. While a round of jobs runs, the rules thread waits for it and the world does not
# change, so the first answer is right for the whole round.
#
# DATA (see path_tiles.s): at 140 the number of the round that runs (0: none), at 144 the last number, at 100000 a table
# with 8 bytes per tile and yield: the number of the round, the answer (2 bytes), the player, the option. An answer is
# written in one piece, so the threads cannot mix them up.
far

# A round of jobs

call 4A1703 992320

    push rbx
    sub rsp,0x20
    movabs rbx,DATA
    mov eax,[rbx+0x144]
    inc eax
    mov [rbx+0x144],eax
    mov [rbx+0x140],eax
    call {992320}
    mov dword ptr [rbx+0x140],0
    add rsp,0x20
    pop rbx
    ret

# The yields of a tile. rdx: the tile, r8d: which yield, r9d: the player, [rsp+28]: the option

call 5F705 37E520

    movabs r11,DATA
    mov eax,[r11+0x140]
    test eax,eax
    jz 9f                                # not in a round
    cmp r8d,7
    ja 9f
    cmp r9d,0xff
    ja 9f
    movzx r10d,word ptr [rdx+0x2a]
    shl r10d,8
    movzx r11d,word ptr [rdx+0x28]
    cmp r11d,0xff
    ja 9f
    add r10d,r11d
    cmp r10d,0x7fff
    ja 9f
    lea r10d,[r8+r10*8]
    movabs r11,DATA+0x100000
    lea r10,[r11+r10*8]                  # its place in the table
    movzx r11d,byte ptr [rsp+0x28]
    shl r11d,8
    or r11d,r9d
    shl r11,48
    or r11,rax                           # what is asked
    mov rax,[r10]
    push rbx
    movabs rbx,0xffff0000ffffffff
    and rbx,rax
    cmp rbx,r11
    pop rbx
    jne 1f
    shl rax,16
    sar rax,48
    ret
1:  push rbx
    push rsi
    sub rsp,0x28
    mov rbx,r10
    mov rsi,r11
    movzx eax,byte ptr [rsp+0x28+0x10+0x28]
    mov [rsp+0x20],al
    call {37E520}
    movsx ecx,ax
    cmp ecx,eax
    jne 2f                               # too big for the table
    movzx ecx,ax
    shl rcx,32
    or rcx,rsi
    mov [rbx],rcx
2:  add rsp,0x28
    pop rsi
    pop rbx
    ret
9:  jmp {37E520}
