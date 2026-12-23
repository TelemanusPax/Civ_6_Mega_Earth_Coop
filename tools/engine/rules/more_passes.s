# AI turns: several steps in a row, not one per message.
#
# The program sends itself (in multiplayer: everyone) the message "GameUpdate", and the rules answer it with one step:
# everything the players whose turn is on do next, usually one AI. Then the display takes over what has changed, and
# only when it is done the next message goes out. With 45 players that is 50 to 60 pauses of 0.05 to 0.3 seconds a turn.
#
# Now one message is good for up to eight steps while no human's turn is on. The display takes over the changes at the
# same time, on another core. How many steps are done depends only on the state of the game, so all computers in a
# multiplayer game do the same ones.
#
# ebx of the calling loop (36398): how many steps are left. gs:[158]: how many were added for this message.
# A player: +288 the turn is on.
far

call 363A0 63E360

    sub rsp,0x28
    call {63E360}                        # the step
    add rsp,0x28
    cmp ebx,1
    jne 9f                               # more to come anyway
    cmp qword ptr gs:[0x158],7
    jae 8f
    sub rsp,0x28
    call HumanTurn
    lea rsp,[rsp+0x28]
    je 8f                                # a human's turn is on
    test ecx,ecx
    jz 8f                                # nobody's turn is on
    inc qword ptr gs:[0x158]
    mov ebx,2                            # one more
    ret
8:  mov qword ptr gs:[0x158],0
9:  ret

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
