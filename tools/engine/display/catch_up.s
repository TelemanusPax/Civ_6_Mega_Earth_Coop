# Display: catch up with the AI in fewer frames.
#
# The rules run ahead of the display (see run_ahead.s), so after the AI's turns the display has to show what is left.
# The game hands out one batch of events per frame. With this it hands out batches until one of them really has to
# be waited for (a fight, a unit on its way), at most 16 per frame. Order and waits stay as they are.
# While much is left, the world is drawn about 7 times a second only, the interface in each frame. The switch is
# the game's own one for "no world"; until the next time the picture stays. world_back.s turns it off again.
#
# rcx: the event queue, rdi: the application

call 6D762 6D420

    push rbx
    push rsi
    push rdi
    push rbp
    sub rsp,0x28
    mov rbx,rcx
    mov rbp,rdi
    mov esi,16
1:  call 7f
    mov edi,eax
    mov rcx,rbx
    call {6D420}                         # one batch
    call 7f
    test eax,eax
    je 8f
    cmp eax,edi                          # nothing could be handed out, or new ones came in
    jae 8f
    dec esi
    jnz 1b
8:  mov rcx,[rbp+0x14f8]                 # the view of the world
    test rcx,rcx
    je 9f
    xor ebx,ebx                          # draw it
    cmp eax,0x4000                       # bytes of events left
    jb 2f
    rdtsc                                # the processor's clock: draw for 1/8 of each 0.14 seconds
    test eax,0x1C000000
    setnz bl
2:  mov [rcx+0xfec],bl
9:  add rsp,0x28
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
