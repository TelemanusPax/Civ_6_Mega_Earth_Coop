# Your territory lets you see two tiles past the border instead of one ("Wider sight" in the game setup).
#
# When a tile changes owner the game adds sight for the new owner on the tile and its 6 neighbours, and takes
# it away from the old owner on the same 7 tiles (two functions do this: 61280 and 616A0). This adds the 12
# tiles of the second ring in the same places, with the same call (35A0B0) and the same arguments, so sight
# that is given is also taken away again.
#
# Only in games with the switch on: Scripts/TerritorySight.lua in the rules mod calls
# PlayersVisibility[0]:ChangeVisibilityCount(0, 0) when the game loads if it is on, (1, 0) if it is off. Both
# change nothing in the game itself; here they set the byte at DATA+28h. A saved game always loads with the
# setting it was started with, so sight added is taken away by the same rule.
#
# The code is too big for the free room in the program, so it is in the memory the launcher adds ("far"), and
# each place calls it through one address in that room. The launcher puts the program's start at DATA+18h.
# The return address tells which place called.
far
farcall 6142D 418BCDE8CB3AFEFF                # 61280, old owner done: mov ecx,r13d / call 44F00
farcall 6160E 418BCCE8EA38FEFF                # 61280, new owner done: mov ecx,r12d / call 44F00
farcall 618AE 448B656F448B7DC7                # 616A0, old owner done: mov r12d,[rbp+6F] / mov r15d,[rbp-39]
farcall 61A92 49FFC74983FF060F8C              # 616A0, loop over the 6 neighbours of the new owner: inc / cmp / jl
farcall 6F93D5 C64424280089742420E8CD0CC6FF   # ChangeVisibilityCount for scripts: the call to 35A0B0

    push rax
    movabs rax,DATA+0x18
    mov rax,[rax]
    neg rax
    add rax,[rsp+8]                      # where it was called from, in the program
    cmp eax,0x61433
    je OldOwner61280
    cmp eax,0x61614
    je NewOwner61280
    cmp eax,0x618B4
    je OldOwner616A0
    cmp eax,0x61A98
    je NewOwner616A0

# A script's ChangeVisibilityCount(plot, change): (0, 0) and (1, 0) are the switch, others go on as before.
Script:
    test r9d,r9d
    jnz 1f
    cmp r8d,1
    ja 1f
    movabs rax,DATA+0x28
    xor r8d,1
    mov [rax],r8b
    mov eax,0x6F93E3
    jmp Return
1:  mov byte ptr [rsp+0x10+0x28],0       # what the replaced instructions did, then on to 35A0B0
    mov [rsp+0x10+0x20],esi
    movabs rax,DATA+0x18
    mov rax,[rax]
    add rax,0x6F93E3
    mov [rsp+8],rax                      # 35A0B0 returns behind the replaced call
    sub rax,0x6F93E3-0x35A0B0
    xchg rax,[rsp]
    ret

OldOwner61280:                           # plot r14, old owner r13d
    pop rax
    sub rsp,8
    mov rcx,r14
    mov edx,r13d
    mov r8d,-1
    call Ring
    add rsp,8
    mov ecx,r13d
    mov eax,0x61435
    jmp Call44F00

NewOwner61280:                           # plot r14, new owner r12d
    pop rax
    sub rsp,8
    mov rcx,r14
    mov edx,r12d
    mov r8d,1
    call Ring
    add rsp,8
    mov ecx,r12d
    mov eax,0x61616

# The replaced call 44F00(ecx), returning to the program at eax.
Call44F00:
    movabs rdx,DATA+0x18
    mov rdx,[rdx]
    add rax,rdx
    mov [rsp],rax
    lea rax,[rdx+0x44F00]
    jmp rax

OldOwner616A0:                           # plot rsi, old owner [rbp-39h]
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    mov rcx,rsi
    mov edx,[rbp-0x39]
    mov r8d,-1
    call Ring
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov r12d,[rbp+0x6F]
    mov r15d,[rbp-0x39]
    mov eax,0x618B6
    jmp Return

NewOwner616A0:                           # plot rsi, new owner r12d, neighbour r15
    inc r15
    cmp r15,6
    jl 1f
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    mov rcx,rsi
    mov edx,r12d
    mov r8d,1
    call Ring
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    mov eax,0x61A9F
    jmp Return
1:  mov eax,0x619C0

# Back to the program at eax, all registers as they are (the one saved first is rax).
Return:
    push rdx
    movabs rdx,DATA+0x18
    mov rdx,[rdx]
    add rax,rdx
    pop rdx
    mov [rsp+8],rax
    pop rax
    ret

# Ring(plot rcx, player edx, change r8d): the change of sight on the 12 tiles two steps from the plot.
Ring:
    movabs rax,DATA+0x28
    cmp byte ptr [rax],0
    je 9f
    test edx,edx
    js 9f
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,0x68
    mov rbx,rcx
    mov r12d,edx
    mov r13d,r8d
    movabs rax,DATA+0x18
    mov r14,[rax]
    lea rax,[r14+0x44D40]
    call rax                             # the map
    mov r15,rax
    mov rcx,rax
    lea rax,[r14+0x52CF0]
    call rax                             # its sight
    mov rbp,rax
    xor esi,esi
2:  movsx edi,word ptr [rbx+0x2A]        # y
    mov eax,edi
    sar eax,1
    movsx edx,word ptr [rbx+0x28]        # x
    sub edx,eax                          # the game's own way between rows and columns, as in 61280
    lea r9,[rip+Steps]
    add edx,[r9+rsi*8]
    add edi,[r9+rsi*8+4]
    mov eax,edi
    sar eax,1
    add edx,eax
    mov r8d,edi
    mov rcx,r15
    mov rax,[r15]
    call qword ptr [rax+0x58]            # the plot there, or none past the edge of the map
    test rax,rax
    jz 3f
    movsx r8d,word ptr [rax+0x2A]
    imul r8d,[r15+0x28]
    movsx eax,word ptr [rax+0x28]
    add r8d,eax
    mov dword ptr [rsp+0x58],0xFFFF
    mov dword ptr [rsp+0x5C],-1
    lea rax,[rsp+0x58]
    mov [rsp+0x48],rax
    mov dword ptr [rsp+0x40],1
    mov dword ptr [rsp+0x38],-1
    mov byte ptr [rsp+0x30],0
    mov byte ptr [rsp+0x28],1
    mov dword ptr [rsp+0x20],-1
    mov rcx,rbp
    mov edx,r12d
    mov r9d,r13d
    lea rax,[r14+0x35A0B0]
    call rax
3:  inc esi
    cmp esi,12
    jb 2b
    add rsp,0x68
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
9:  ret

Steps:                                   # the second ring, in the game's direction steps
    .long -2,0, -2,1, -2,2, -1,-1, -1,2, 0,-2, 0,2, 1,-2, 1,1, 2,-2, 2,-1, 2,0
