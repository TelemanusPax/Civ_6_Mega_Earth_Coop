# Districts: on water, a strategic resource needs the technology of its improvement.
#
# A finished district gives its city the resource under it as soon as the player can see the resource. On land that
# is never earlier than with the improvement. Oil in the sea is different: Refining shows it, an Offshore Oil Rig
# needs Plastics. So a district on water asks for the technologies of all improvements of the resource. Only
# resources with the mark of resource_districts.s are checked.
#
# rbx: the tile, then the resource, rsi: the player's resources, ebp: the district or -1

at 31F69B 0FBF5B40488BCE

    cmp word ptr [rbx+0x2c],15           # the terrain: 15 coast, 16 ocean
    setae [rsp+0x48]                     # room of the caller that this function does not use
    movsx ebx,word ptr [rbx+0x40]        # the original instructions
    mov rcx,rsi
    jmp {31F6A2}

at 31F6AD 83FDFF7404

    cmp ebp,-1
    je {31F6B6}                          # no district, the original way
    cmp byte ptr [rsp+0x48],0
    je {31F6B2}                          # on land: yes
    call {7D1700}                        # all resources
    mov rax,[rax]
    mov rax,[rax+rbx*8]
    mov al,[rax+0x70]
    and al,0x18
    cmp al,0x18
    jne {31F6B2}
    call {7D0F20}                        # all improvements
    mov rdi,[rax]
    mov rbp,[rax+8]
1:  cmp rdi,rbp
    je {31F6B2}                          # every technology is there: yes
    mov rcx,[rdi]
    add rdi,8
    test rcx,rcx
    je 1b
    mov rax,[rcx+0x1e8]                  # its resources
    mov rdx,[rcx+0x1f0]
2:  cmp rax,rdx
    je 1b
    mov r8,[rax]
    add rax,8
    test r8,r8
    je 2b
    mov r8,[r8+0x38]
    test r8,r8
    je 2b
    cmp [r8+0x14],ebx
    jne 2b
    mov rax,[rcx+0x160]                  # its technology
    test rax,rax
    je 1b
    mov edx,[rax+0x14]
    mov rax,[rsi+0x360]
    mov rcx,[rax+0x718]
    call {333EA0}                        # does the player have it?
    test al,al
    jne 1b
    jmp {31F710}                         # no
