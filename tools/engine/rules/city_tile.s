# When the yields of a tile change, the game asks whether the tile belongs to a certain city. For that it makes a
# list of all tiles of the city by looking at every tile of the map, 26,680 on this one, and then searches the list
# for the one tile. This looks at the one tile only, in the same way, and returns a list with it or an empty one.
# It took about 15 % of the computing time of a turn.
#
# rcx: the tiles, rdx: the city (player, kind, number), r8: the list, r15: the tile

call 9684A9 EB40

    push rbx
    push rsi
    push rdi
    push rbp
    sub rsp,0x28
    mov rbp,rcx
    mov rsi,rdx
    mov rdi,r8
    mov rcx,r15
    call {5F2D0}                         # number of the tile
    mov ebx,eax
    mov rcx,[rbp+0x10]
    cmp ebx,[rcx+0x30]
    jae 9f
    mov [rsp+0x20],ebx
    mov edx,ebx
    mov rax,[rcx]
    call [rax+0x90]
    mov rcx,rax
    mov rdx,[rax]
    call [rdx+0x30]                      # its owner
    movsx ecx,byte ptr [rax+0x1c]
    mov edx,[rax+0xc]
    cmp cx,[rsi]
    jne 9f
    cmp edx,[rsi+4]
    jne 9f
    cmp word ptr [rsi+2],2
    jne 9f
    lea r8,[rsp+0x20]
    mov rdx,[rdi+8]
    mov rcx,rdi
    call {34DF40}                        # add it to the list
9:  add rsp,0x28
    pop rbp
    pop rdi
    pop rsi
    pop rbx
    ret
