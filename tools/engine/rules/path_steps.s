# Path search: steps that cannot lead to a better path are not looked at, and starting a search does not touch the map.
#
# The search opens a tile and looks at the step to each of its neighbours: is it allowed (units: 1AA5C0, trade routes:
# 393100, both expensive), what does it cost, is the neighbour reached cheaper than so far. More than half of the
# neighbours have been reached already at a cost that is not higher than the cost of the open tile itself. No step
# costs less than nothing, so these cannot get better, whatever the answer. Now they are passed over.
#
# One thing would be lost: the game remembers for each tile which neighbours it looked at, and goes through them again
# if the tile itself is reached cheaper AFTER it was opened (59150). That is very rare. If it happens, the search is
# broken off and done again in the old way, so the path is always the one the game would have found. The target tile is
# always looked at, because a step to it can end the search (+E9).
#
# The second part: every search first went through all tiles of the map (3 MB) to take back one mark, "the facts about
# this tile are known" (+50, bit 0, used by 1AA100 only). Now a tile keeps the number of the search in which the facts
# were found (+4C, unused before), so no mark has to be taken back. A search that goes on with the tiles of the one
# before (dil) keeps its number (+EC of the search, unused before).
#
# gs:[140]: 1 while a search is done in the old way, gs:[148]: it has to be, gs:[150]: the number for the tiles.
# A tile: +1C its cost, +30 x, +32 y, +34 0 open, 1 done, -1 not reached. DATA (see path_tiles.s): at 160 how many
# searches were done again.
far

# A search. rcx: the search, edx, r8d, r9d and three more on the stack

at 58000 48895C2410

    push rbx
    push rsi
    push rdi
    push rbp
    sub rsp,0x48
    mov rbx,rcx
    mov esi,edx
    mov edi,r8d
    mov ebp,r9d
    mov qword ptr gs:[0x140],0
    mov qword ptr gs:[0x148],0
1:  mov eax,[rbx+0xec]                # the tiles of the search before, if it goes on with them
    mov gs:[0x150],eax
    mov rax,[rsp+0x90]
    mov [rsp+0x20],rax
    mov rax,[rsp+0x98]
    mov [rsp+0x28],rax
    mov rax,[rsp+0xa0]
    mov [rsp+0x30],rax
    call Search
    cmp qword ptr gs:[0x148],0
    je 9f
    movabs rcx,DATA
    lock inc dword ptr [rcx+0x160]
    mov qword ptr gs:[0x148],0
    mov qword ptr gs:[0x140],1
    mov byte ptr [rbx+0xe6],0            # start from nothing
    mov rcx,rbx
    mov edx,esi
    mov r8d,edi
    mov r9d,ebp
    jmp 1b
9:  add rsp,0x48
    pop rbp
    pop rdi
    pop rsi
    pop rbx
    ret

Search:
    mov [rsp+0x10],rbx                   # the original instruction
    jmp {58005}

# A step. rbx: the search, r14: from, rdi: to, rax: what decides whether it is allowed

at 57E97 FFD0C1E008

    movzx r10d,word ptr [rdi+0x34]
    cmp r10d,1
    ja 8f                                # not reached yet
    mov r10d,[rdi+0x1c]
    cmp r10d,[r14+0x1c]
    jg 8f                                # it could get better
    lea r10,[rip+{393100}]
    cmp rax,r10
    je 2f
    lea r10,[rip+{1AA5C0}]
    cmp rax,r10
    jne 8f                               # another kind of search
    movsx r10d,word ptr [rdi+0x30]
    cmp r10d,[rbx+0xd8]
    jne 2f
    movsx r10d,word ptr [rdi+0x32]
    cmp r10d,[rbx+0xdc]
    je 8f                                # the target
2:  cmp qword ptr gs:[0x140],0
    jne 8f
    xor eax,eax                          # as if it were not allowed
    jmp {57E9C}
8:  call rax
    shl eax,8
    jmp {57E9C}

# A tile that was done has been reached cheaper. rcx: the search, rdx: the tile

call 58ADF 59150

    cmp qword ptr gs:[0x140],0
    jne 1f
    mov qword ptr gs:[0x148],1           # again, in the old way
    mov byte ptr [rcx+0xe9],1            # and stop this one
    ret
1:  jmp {59150}

# No walk over the map

at 5817C 458BD344399BC8000000

    mov eax,gs:[0xF8]                    # the number of this search
    mov [rbx+0xec],eax
    mov gs:[0x150],eax
    jmp {581D0}

at 1AA10F 41F6405001

    mov eax,gs:[0x150]
    cmp eax,[r8+0x4c]
    sete al
    test al,al                           # not zero: known
    jmp {1AA114}

at 1AA1B2 804F5001488BCE

    or byte ptr [rdi+0x50],1             # the original instructions
    mov ecx,gs:[0x150]
    mov [rdi+0x4c],ecx
    mov rcx,rsi
    jmp {1AA1B9}
