# Display: the world is drawn normally, unless catch_up.s decides otherwise later in the same frame.
#
# rdi: the application

call 6D6DC F3F90

    mov rax,[rdi+0x14f8]                 # the view of the world
    test rax,rax
    je 1f
    mov byte ptr [rax+0xfec],0
1:  jmp {F3F90}                          # the original function
