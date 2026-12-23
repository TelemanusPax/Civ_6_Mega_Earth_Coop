# The display gets copies of AI players and their cities when a human's turn starts, not after every change.
#
# After each change that can concern all cities of a player (a governor, an alliance, a policy, a deal, a bonus) the
# rules put a full copy of every one of these cities into the list for the display: all yields with the texts that
# explain them, loyalty, religion, districts. That was 11 % of the computing of a late turn, for copies that the next
# ones replaced before anyone could look at them.
#
# In the same way every natural disaster at the start of a turn made the rules calculate the yields of all tiles of the map again, for the
# yield icons (3D26F0, always for the player at this computer, so the AI cannot use them): another 4 %.
#
# The same goes for the records of a player: diplomacy (B6D60), culture (B3D50), religion (C0940), science (C45E0) and
# treasury (C66E0), 9 % of the computing. Each copy is the whole record with all texts and replaces the one before.
#
# This notes the player (72F80 is "all cities of a player") and the icons. They are done at the end of the step of the
# rules if a human's turn is on then, before anything can be clicked, and otherwise only every 17 seconds or so, for the
# names on the map. Human players are never held back, and nothing is while a human's turn is on, so that what the interface shows
# after a change is right. A missing copy has the number -1, which the display skips. The display takes a copy only from kinds of events that it knows it from: C2F385C0 is one for
# all of these but diplomacy, 8953F126 one for diplomacy. Only the copy is sent, not the event itself. Copies of single cities
# (growth, production, a new owner) stay as they are. The rules never read what is made here, so nothing changes for
# the AI.
#
# When a human's turn starts, everybody who was noted in the turns before is copied once more, and the humans too. A player's income also
# changes when others start their turns, without any news of it. (Without this the interface showed the old income of some players.)
#
# gs:[138] (TEB.UserReserved, see path_back.s): 1 while this thread does a step. DATA (see path_tiles.s): at 100 one
# byte per player for the cities, at 200 one per player for the records, at 180 and 240 the same for all since the last human's turn, at 149 one for "a human's turn is on", at 148 one for "something is noted", at 150 the time of the last copies, at 158 the owner of the icons.
# A player: +288 the turn is on.
far

# One step of the rules. ecx, rdx: what to do

call 37353 37B50

    push rbx
    push rsi
    push rdi
    sub rsp,0x20
    mov qword ptr gs:[0x138],1
    call {37B50}                         # the step
    mov qword ptr gs:[0x138],0
    movabs rbx,DATA
    call HumanTurn
    sete al
    mov cl,[rbx+0x149]
    mov [rbx+0x149],al
    test al,al
    jz 1f
    test cl,cl
    jnz 2f
    call Everybody                       # it has just started
2:  cmp byte ptr [rbx+0x148],0
    je 9f
    jmp 3f
1:  cmp byte ptr [rbx+0x148],0
    je 9f
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[rbx+0x150]
    shr rax,36
    jz 9f                                # not long ago
3:  rdtsc
    shl rdx,32
    or rax,rdx
    mov [rbx+0x150],rax
    mov byte ptr [rbx+0x148],0
    mov rcx,[rbx+0x158]
    mov qword ptr [rbx+0x158],0
    test rcx,rcx
    jz 3f
    call {3D26F0}
3:  xor ebx,ebx
4:  movabs rax,DATA
    cmp byte ptr [rax+rbx+0x100],0
    je 5f
    mov byte ptr [rax+rbx+0x100],0
    mov ecx,0xC2F385C0
    mov edx,ebx
    call {72F80}
5:  movabs rax,DATA
    movzx esi,byte ptr [rax+rbx+0x200]   # which records
    mov byte ptr [rax+rbx+0x200],0
    test esi,1
    jz 6f
    mov ecx,0x8953F126
    mov edx,ebx
    call {B7630}
6:  test esi,2
    jz 6f
    mov ecx,0xC2F385C0
    mov edx,ebx
    call {B4490}
6:  test esi,4
    jz 6f
    mov ecx,0xC2F385C0
    mov edx,ebx
    call {C0F60}
6:  test esi,8
    jz 6f
    mov ecx,ebx
    call {44F00}                         # the player
    mov rcx,rax
    mov dl,1
    call {C45E0}
    mov ecx,0x3A22CAEC
    call Add
6:  test esi,0x10
    jz 6f
    mov ecx,ebx
    call {44F00}
    mov rcx,rax
    mov dl,1
    call {C66E0}
    mov ecx,0xCDF04E2F
    call Add
6:  inc ebx
    cmp ebx,0x40
    jb 4b
9:  add rsp,0x20
    pop rdi
    pop rsi
    pop rbx
    ret

Everybody:                               # notes all human players, and all others that were noted since the last human's turn
    push rbx
    push rsi
    push rdi
    sub rsp,0x20
    movabs rdi,DATA
    mov rsi,[rip+{B8E140}]               # the players
    test rsi,rsi
    jz 9f
    mov rsi,[rsi+0x20]
    xor ebx,ebx
1:  mov rcx,[rsi+rbx*8]
    test rcx,rcx
    jz 3f
    call {2F9830}                        # a human
    test al,al
    jz 2f
    mov byte ptr [rdi+rbx+0x180],1
    mov byte ptr [rdi+rbx+0x240],0x1f
2:  mov al,[rdi+rbx+0x180]
    or [rdi+rbx+0x100],al
    mov byte ptr [rdi+rbx+0x180],0
    mov al,[rdi+rbx+0x240]
    or [rdi+rbx+0x200],al
    mov byte ptr [rdi+rbx+0x240],0
3:  inc ebx
    cmp ebx,0x40
    jb 1b
    mov byte ptr [rdi+0x148],1
9:  add rsp,0x20
    pop rdi
    pop rsi
    pop rbx
    ret

Add:                                     # puts copy eax of the kind ecx into the list for the display
    shl rax,32
    mov r8d,ecx
    or r8,rax
    mov rcx,[rip+{B8AA80}]
    mov edx,0xC2F385C0
    mov rax,[rcx]
    jmp qword ptr [rax+0xB0]

Hold:                                    # rcx: a player. Equal: its copies can wait. Changes no register but rax
    push rcx
    push rdx
    push r8
    sub rsp,0x28
    cmp qword ptr gs:[0x138],0
    je 1f                                # not in a step
    test rcx,rcx
    jz 1f
    call {2F9830}                        # a human
    test al,al
    jnz 1f
    call HumanTurn
    je 1f
    movabs rax,DATA
    mov byte ptr [rax+0x148],1
    cmp eax,eax
    jmp 2f
1:  or eax,1                             # not equal
2:  lea rsp,[rsp+0x28]
    pop r8
    pop rdx
    pop rcx
    ret

HumanTurn:                               # equal: a human's turn is on; ecx: 0 if nobody's is. Changes the free registers
    push rbx
    push rsi
    push rdi
    sub rsp,0x20
    xor ebx,ebx
    xor edi,edi
    mov rsi,[rip+{B8E140}]               # the players
    test rsi,rsi
    jz 3f
    mov rsi,[rsi+0x20]
1:  mov rcx,[rsi+rbx*8]
    test rcx,rcx
    jz 2f
    cmp byte ptr [rcx+0x288],0           # the turn is on
    je 2f
    inc edi
    call {2F9830}                        # a human
    test al,al
    jnz 4f
2:  inc ebx
    cmp ebx,0x40
    jb 1b
3:  mov ecx,edi
    cmp ebx,-1                           # not equal
    jmp 5f
4:  mov ecx,edi
    cmp ebx,ebx
5:  lea rsp,[rsp+0x20]
    pop rdi
    pop rsi
    pop rbx
    ret

# All cities of a player. ecx: the change, edx: the player

also at 72F80 48895C2410

    cmp edx,0x40
    jae 9f
    push rcx
    mov rcx,[rip+{B8E140}]               # the players
    mov rcx,[rcx+0x20]
    movsxd rax,edx
    mov rcx,[rcx+rax*8]
    sub rsp,8
    call Hold
    lea rsp,[rsp+8]
    pop rcx
    jne 9f
    mov r8d,edx
    movabs rax,DATA
    mov byte ptr [rax+r8+0x100],1
    mov byte ptr [rax+r8+0x180],1
    ret
9:  mov [rsp+0x10],rbx                   # the original instruction
    jmp {72F85}

# The records of a player. rcx: the player. Result: the number of the copy

# Diplomacy

also at B6D60 48895C2408

    call Hold
    jne 9f
    mov eax,[rcx+0xD8]
    movabs r8,DATA
    or byte ptr [r8+rax+0x200],1
    or byte ptr [r8+rax+0x240],1
    or eax,-1
    ret
9:  mov [rsp+0x8],rbx
    jmp {B6D65}

# Culture

also at B3D50 48895C2410

    call Hold
    jne 9f
    mov eax,[rcx+0xD8]
    movabs r8,DATA
    or byte ptr [r8+rax+0x200],2
    or byte ptr [r8+rax+0x240],2
    or eax,-1
    ret
9:  mov [rsp+0x10],rbx
    jmp {B3D55}

# Religion

also at C0940 48895C2408

    call Hold
    jne 9f
    mov eax,[rcx+0xD8]
    movabs r8,DATA
    or byte ptr [r8+rax+0x200],4
    or byte ptr [r8+rax+0x240],4
    or eax,-1
    ret
9:  mov [rsp+0x8],rbx
    jmp {C0945}

# Science

also at C45E0 48895C2410

    call Hold
    jne 9f
    mov eax,[rcx+0xD8]
    movabs r8,DATA
    or byte ptr [r8+rax+0x200],8
    or byte ptr [r8+rax+0x240],8
    or eax,-1
    ret
9:  mov [rsp+0x10],rbx
    jmp {C45E5}

# Treasury

also at C66E0 48895C2408

    call Hold
    jne 9f
    mov eax,[rcx+0xD8]
    movabs r8,DATA
    or byte ptr [r8+rax+0x200],16
    or byte ptr [r8+rax+0x240],16
    or eax,-1
    ret
9:  mov [rsp+0x8],rbx
    jmp {C66E5}

# The yields of all tiles for the icons. rcx: their owner

at 3D26F0 48894C2408

    cmp qword ptr gs:[0x138],0
    je 9f                                # not in a step
    movabs rax,DATA
    mov [rax+0x158],rcx
    mov byte ptr [rax+0x148],1
    ret
9:  mov [rsp+8],rcx                      # the original instruction
    jmp {3D26F5}
