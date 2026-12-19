# Districts: a visible resource on the tile does not stop a district if the mod marked the resource
# (mods/MegaEarthRules/Data/ResourceDistricts.sql sets NoRiver and RequiresRiver, which never occur together
# otherwise). Without the mark the check is the original one: only resources that can be harvested.
#
# eax: the resource or -1, r14: the tile, dil: 0

at 25A751 744D4038BC24C0000000

    cmp eax,-1
    je {25A7A0}                          # no resource in the way
    movsx ebx,word ptr [r14+0x40]
    call {7D1700}                        # all resources
    mov rdx,[rax]
    mov rcx,[rdx+rbx*8]
    mov al,[rcx+0x70]
    and al,0x18                          # NoRiver and RequiresRiver
    cmp al,0x18
    je {25A7A0}
    cmp [rsp+0xc0],dil                   # the original instructions
    jmp {25A75B}
