# Display: catch up with the AI in fewer frames.
#
# The rules run ahead of the display (see run_ahead.s), so the display always has something left to show. The game hands
# out one batch of events per frame, and only while the rules rest. The rules go on after that frame, so all that it
# does makes the turn longer. With this it hands out batches until one of them really has to be waited for (a fight).
# While much is left:
#  * a unit's next step does not wait a frame for the one before,
#  * the world is not drawn in these frames, the interface is. It is drawn while the rules work. If the display has to
#    wait for a fight, it is drawn about 7 times a second. The switch is the game's own one for "no world"; until the
#    next time the picture stays. world_back.s turns it off again.
#
# DATA is memory from the launcher: at 0, 1 while much is left.
#
# rcx: the event queue, rdi: the application

call 6D762 6D420

    push rbx
    push rsi
    push rdi
    push rbp
    push r12
    sub rsp,0x20
    mov rbx,rcx
    mov rbp,rdi
    mov esi,4096
    call 7f
    mov r12d,eax                         # bytes of events at the start
1:  mov edi,eax
    movabs rcx,DATA
    cmp eax,0x4000
    seta [rcx]
    mov rcx,rbx
    call {6D420}                         # one batch
    call 7f
    test eax,eax
    je 8f
    cmp eax,edi                          # nothing could be handed out, or new ones came in
    jae 8f
    dec esi
    jnz 1b
8:  movabs rcx,DATA
    mov byte ptr [rcx],0
    mov rcx,[rbp+0x14f8]                 # the view of the world
    test rcx,rcx
    je 9f
    xor ebx,ebx                          # draw it
    cmp r12d,0x4000
    jb 2f
    mov bl,1                             # do not
    cmp eax,0x4000
    jb 2f
    rdtsc                                # the processor's clock: draw for 1/8 of each 0.14 seconds
    test eax,0x1C000000
    setnz bl
2:  mov [rcx+0xfec],bl
9:  add rsp,0x20
    pop r12
    pop rbp
    pop rdi
    pop rsi
    pop rbx
    ret
7:  mov eax,[rbx+4]                      # size of the list that waits
    lea rax,[rax+rax*8]
    shl rax,4
    add rax,rbx
    mov ecx,[rax+0x50]
    and ecx,1
    lea rcx,[rcx+rcx*2]
    mov eax,[rax+rcx*8+0x30]
    ret

# Does this event wait for the one before? "A unit has arrived" (flag 1) makes the next events of the unit wait.
# While much is left they do not. The unit may even be gone before it has arrived: unit_removed.s takes care of that.

at 67E6D 41F6403801

    movabs rax,DATA
    cmp byte ptr [rax],0
    jne {6827F}                          # no
    test byte ptr [r8+0x38],1            # the original instructions
    je {6827F}
    jmp {67E78}
