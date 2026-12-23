# AI diplomacy: what the AI asks about cities is remembered while one player weighs deals and wars.
#
# To find out what a deal is worth, the AI adds up the income of both sides, city by city, for every deal it thinks of,
# and looks at the amenities of all cities and at the loyalty around them. Per turn that was 260000 calculations of a
# city's yield, 870000 of its amenities and 34000 of loyalty, and 9 of 10 gave what was known already. The game has
# a memory for the yields itself (+1950 of the city), but has it switched on for the strategy part of the turn only.
#
# The values are the game's own, only kept. They are used only
#   - during one player's diplomacy (42DC20), and
#   - inside the three functions that only look (42BA60 searches for a deal, 2A8920 checks one, 534200 weighs a war).
# Anything that is carried out outside these (an effect of any kind: 99FF40, a deal: 57EBD0) starts afresh. Checked
# in a running game by calculating all of them again for a turn: not one was different.
#
# Per thread (TEB.UserReserved, see path_back.s): gs:[110] number of the memory, 0 outside of diplomacy; gs:[118] return
# address of the function that only looks, gs:[120] not 0 inside of it; gs:[128] return address of the diplomacy.
# DATA (see path_tiles.s): at 4 the last number; at 50000 yields, at 70000 the rest: 8192 entries each of what was
# asked (8 bytes), number, answer.

# One player's diplomacy.

far

at 42DC20 488BC4554155

    cmp qword ptr gs:[0x110],0
    jne 1f
    call 5f
    pop rax
    mov gs:[0x128],rax
    lea rax,[rip+2f]
    push rax
1:  mov rax,rsp                          # the original instructions
    push rbp
    push r13
    jmp {42DC26}
2:  mov qword ptr gs:[0x110],0
    jmp qword ptr gs:[0x128]

5:  push rcx                             # a new number
    movabs rcx,DATA
    mov eax,1
    lock xadd [rcx+4],eax
    inc eax
    mov gs:[0x110],rax
    pop rcx
    ret

# Something is carried out: an effect, a deal.

also at 99FF40 48895C2410

    cmp qword ptr gs:[0x120],0
    jne 1f
    cmp qword ptr gs:[0x110],0
    je 1f
    call 5b
1:  mov [rsp+0x10],rbx                   # the original instruction
    jmp {99FF45}

also at 57EBD0 488BC44156

    cmp qword ptr gs:[0x110],0
    je 1f
    call 5b
1:  mov rax,rsp                          # the original instructions
    push r14
    jmp {57EBD5}

# The three functions that only look.

at 42BA60 488BC44C894820

    call 5f
    mov rax,rsp                          # the original instructions
    mov [rax+0x20],r9
    jmp {42BA67}

5:  cmp qword ptr gs:[0x120],0
    jne 1f
    mov rax,gs:[0x110]
    test rax,rax
    je 1f
    mov gs:[0x120],rax
    mov rax,[rsp+8]
    mov gs:[0x118],rax
    lea rax,[rip+2f]
    mov [rsp+8],rax
1:  ret
2:  mov qword ptr gs:[0x120],0
    jmp qword ptr gs:[0x118]

also at 2A8920 405553564156

    call 5b
    push rbp                             # the original instructions
    push rbx
    push rsi
    push r14
    jmp {2A8926}

also at 534200 488BC448894808

    call 5b
    mov rax,rsp                          # the original instructions
    mov [rax+8],rcx
    jmp {534207}

# So does the list of what could be in a deal (58A690). It asks for a player's income for every kind of thing.

also at 58A690 415441564157

    call 5b
    push r12                             # the original instructions
    push r14
    push r15
    jmp {58A696}

# A city's yield. rsi: the city, rbp: the yield, rbx: where it goes

at 13345C 488D8ED0100000

    cmp qword ptr gs:[0x120],0
    je 1f
    call 5f
    jne 1f
    mov eax,[r8+12]
    mov [rbx],eax
    jmp {1334A5}
1:  lea rcx,[rsi+0x10d0]                 # the original instruction
    jmp {133463}

5:  lea r10,[rsi+rbp]                    # its entry; equal if it is known
    mov rax,rsi
    shr rax,4
    imul eax,eax,-1640531535
    shr eax,16
    xor eax,ebp
    and eax,0x1fff
    shl eax,4
    movabs r8,DATA
    lea r8,[r8+rax+0x50000]
    mov r9d,gs:[0x110]
    cmp [r8+8],r9d
    jne 1f
    cmp [r8],r10
1:  ret

also call 13349C 73980

    sub rsp,0x28
    call {73980}                         # the original function
    add rsp,0x28
    cmp qword ptr gs:[0x120],0
    je 1f
    call 5b
    mov [r8],r10
    mov [r8+8],r9d
    mov eax,[rbx]
    mov [r8+12],eax
1:  ret

# A city's amenities. rcx: the city's growth

at 123860 48894C2408

    cmp qword ptr gs:[0x120],0
    je 1f
    mov r11,rcx
    call 5f
    je 2f
    push r11
    push r10
    sub rsp,0x28
    call 1f
    add rsp,0x28
    pop r10
    pop r11
6:  mov [r10],r11                        # keep the answer
    mov [r10+12],eax
    mov r11d,gs:[0x110]
    mov [r10+8],r11d
2:  ret
1:  mov [rsp+8],rcx                      # the original instruction
    jmp {123865}

5:  imul r10,r11,-1640531535             # r11: what is asked. Its entry, and the answer; equal if it is known
    mov rax,r10
    shr rax,17
    xor r10,rax
    and r10d,0x1fff
    shl r10d,4
    movabs rax,DATA
    lea r10,[rax+r10+0x70000]
    mov eax,gs:[0x110]
    cmp [r10+8],eax
    jne 1f
    cmp [r10],r11
    mov eax,[r10+12]
1:  ret

# The loyalty around a tile. rcx: where the answer goes, edx: the player, r8: x and y of the tile, r9b: an option

also at 114D90 44884C2420

    cmp qword ptr gs:[0x120],0
    je 1f
    movzx r11d,dx
    shl r11,16
    mov r11w,[r8]
    shl r11,16
    mov r11w,[r8+4]
    shl r11,8
    mov r11b,r9b
    bts r11,63                           # not a city
    call 5b
    je 3f
    push r11
    push r10
    push rcx
    sub rsp,0x20
    call 1f
    add rsp,0x20
    pop rcx
    pop r10
    pop r11
    mov eax,[rcx]
    call 6b
3:  mov [rcx],eax
    mov rax,rcx
    ret
1:  mov [rsp+0x20],r9b                   # the original instruction
    jmp {114D95}

# A player's gold per turn, before and without costs. rcx: the treasury, rdx: where the answer goes
# It adds up all cities, or all units, buildings and districts.

also at 343270 40534881EC80000000

    cmp qword ptr gs:[0x120],0
    je 1f
    mov r11,rcx
    call 5b
    jne 2f
    mov [rdx],eax
    mov rax,rdx
    ret
2:  push rdx
    push r11
    push r10
    sub rsp,0x20
    call 1f
    add rsp,0x20
    pop r10
    pop r11
    pop rdx
    mov eax,[rdx]
    call 6b
    mov rax,rdx
    ret
1:  push rbx                             # the original instructions
    sub rsp,0x80
    jmp {343279}

also at 3432C0 40534881EC80000000

    cmp qword ptr gs:[0x120],0
    je 1f
    lea r11,[rcx+1]                      # not the income
    call 5b
    jne 2f
    mov [rdx],eax
    mov rax,rdx
    ret
2:  push rdx
    push r11
    push r10
    sub rsp,0x20
    call 1f
    add rsp,0x20
    pop r10
    pop r11
    pop rdx
    mov eax,[rdx]
    call 6b
    mov rax,rdx
    ret
1:  push rbx                             # the original instructions
    sub rsp,0x80
    jmp {3432C9}

# The costs once more, as a sum with room for a text (not asked for here). rdx: the sum, 60h bytes

also call 58554F 341EE0

    cmp qword ptr gs:[0x120],0
    je 1f
    lea r11,[rcx+1]
    call 5b
    jne 2f
    xorps xmm0,xmm0
    movups [rdx],xmm0
    movups [rdx+0x10],xmm0
    movups [rdx+0x20],xmm0
    movups [rdx+0x30],xmm0
    movups [rdx+0x40],xmm0
    movups [rdx+0x50],xmm0
    mov [rdx+0x10],eax
    mov rax,rdx
    ret
2:  push rdx
    push r11
    push r10
    sub rsp,0x30
    call {341EE0}
    mov rcx,rax
    lea rdx,[rsp+0x28]
    call {76460}                         # the sum as a number
    mov eax,[rsp+0x28]
    add rsp,0x30
    pop r10
    pop r11
    pop rdx
    call 6b
    mov rax,rdx
    ret
1:  jmp {341EE0}
