# Path search: whether enemies stop the unit on a tile is found out once per search, not once per neighbour.
#
# The search looks at a tile from up to six sides. Each time it asks the same two questions about the tile (is it
# next to an enemy that the unit has to stop for, counted in two ways), and looks at the units on seven tiles for
# that. The answer depends on the tile and the search only.
#
# Every search gets a number. It is in gs:[F8] (TEB.UserReserved, see path_back.s) while the search runs, 0 otherwise.
# The answers are in a table, per tile, together with the number, so an old one is never used. One answer is
# written in one piece, so searches of several threads cannot mix them up; at worst one is found out again.
#
# DATA is memory from the launcher: at 0 the last number, at 1000 and 21000 the tables.

# The start of a search.

at 58075 8981E0000000

    mov [rcx+0xe0],eax                   # the original instruction
    push rax
    push rdx
    movabs rdx,DATA
    mov eax,1
    lock xadd [rdx],eax
    inc eax
    and eax,0x7fffffff
    mov gs:[0xF8],eax
    mov qword ptr gs:[0xE8],0            # path_back.s: nothing known of this search yet
    mov qword ptr gs:[0x100],0           # path_list.s: the same
    pop rdx
    pop rax
    jmp {5807B}

# The end of a search.

at 58430 488B5C2458

    mov dword ptr gs:[0xF8],0
    mov rbx,[rsp+0x58]                   # the original instruction
    jmp {58435}

# The two questions. rcx: the unit, r8: the tile, r9 and the fifth argument belong to the search.

call 1A7925 1A8440

    lea rax,[rip+{1A8440}]
    mov r10d,0x1000                      # its table
    jmp 1f

also call 1A7A1B 1A8550

    lea rax,[rip+{1A8550}]
    mov r10d,0x21000
1:  cmp dword ptr gs:[0xF8],0
    je 9f                                # not in a search
    movzx r11d,word ptr [r8+0x2a]
    shl r11d,8
    add r11w,[r8+0x28]
    cmp r11d,0x7fff
    ja 9f
    lea r10d,[r10+r11*4]
    movabs r11,DATA
    add r11,r10
    mov r10d,gs:[0xF8]
    add r10d,r10d
    xor r10d,[r11]                       # number of the search * 2 + answer
    cmp r10d,1
    ja 2f
    mov eax,r10d
    ret
2:  sub rsp,0x38
    mov [rsp+0x28],r11
    mov r11,[rsp+0x60]                   # the fifth argument
    mov [rsp+0x20],r11
    call rax
    xor ecx,ecx
    test al,al
    setne cl
    mov eax,gs:[0xF8]
    add eax,eax
    or eax,ecx
    mov r11,[rsp+0x28]
    mov [r11],eax
    mov eax,ecx
    add rsp,0x38
    ret
9:  jmp rax
