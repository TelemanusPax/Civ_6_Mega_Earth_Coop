# Districts: only a finished district fills the stockpile of its strategic resource.
#
# The game decides in two places whether a district supplies what is under it. The list of a city's resources (31F640,
# see sea_resources.s) asks whether the district is finished. The step that fills the stockpile every turn only asks
# whether it is pillaged, so a district supplied its resource from the moment it was placed, and one in the sea without
# the technology of the Offshore Oil Rig. Now this step also asks whether it is finished, and then the same function as the list.
#
# rcx: the district, r15: its tile, [rsp+c0] of the caller: the player's resources. Answer: not 0 for no

call 320465 192900

    cmp byte ptr [rcx+0x3f8],0           # finished
    je 1f
    cmp byte ptr [rcx+0x458],0           # pillaged
    jne 1f
    sub rsp,0x28
    mov r9d,[rcx+0xf0]                   # its type
    or r8d,-1                            # no improvement
    mov rdx,r15
    mov rcx,[rsp+0xf0]
    call {31F640}
    add rsp,0x28
    cmp eax,-1
    sete al
    ret
1:  mov al,1
    ret
